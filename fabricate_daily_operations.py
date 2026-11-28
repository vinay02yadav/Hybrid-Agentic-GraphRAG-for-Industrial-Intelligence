"""Build a deterministic, two-month multi-document industrial demo corpus.

Run from the colab directory: python fabricate_daily_operations.py
All records are synthetic. The corpus encodes evidence in separate documents;
it does not export hand-authored entity relationships or a graph edge list.
"""
from __future__ import annotations

import csv
import json
import random
import shutil
from datetime import date, datetime, timedelta
from email.message import EmailMessage
from pathlib import Path

BASE = Path(__file__).resolve().parent / "industrial_intelligence_platform"
START = date(2025, 3, 1)
DAYS = 60
SEED = 20250301

STATIC = BASE / "Layer0_Static"
EVENTS = BASE / "Layer1_Events"
DYNAMIC = BASE / "Layer2_Dynamic"
GRAPH = BASE / "Layer3_Graph"

KINDS = {
    "Operator_Logs": ".md", "Shift_Handovers": ".md", "Emails": ".eml",
    "Work_Orders": ".md", "Inspections": ".md", "Incident_Reports": ".md",
    "Audits": ".md", "Purchase_Orders": ".md", "SCADA_Logs": ".csv",
    "Scanned_Documents": ".md",
}

def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip() + "\n", encoding="utf-8")

def frontmatter(doc_id: str, kind: str, day: date, author: str, department: str, status: str = "Issued") -> str:
    return (f"---\ndocument_id: {doc_id}\ndocument_type: {kind}\ndate: {day.isoformat()}\n"
            f"author: {author}\ndepartment: {department}\nstatus: {status}\nsynthetic: true\n---\n\n")

def load_assets() -> list[dict[str, str]]:
    path = STATIC / "Asset_Register" / "master_assets.csv"
    if not path.exists():
        raise FileNotFoundError(f"Expected existing asset register at {path}")
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) < 4 or not {"Asset_ID", "Type", "Location"}.issubset(rows[0]):
        raise ValueError("Asset register must contain at least four assets and Asset_ID, Type, Location fields")
    return rows

def reset_generated_records() -> None:
    # Keep the established directory hierarchy but replace old synthetic event files.
    for directory in (EVENTS, *(DYNAMIC / name for name in KINDS)):
        if directory.exists():
            shutil.rmtree(directory)
        directory.mkdir(parents=True, exist_ok=True)
    GRAPH.mkdir(parents=True, exist_ok=True)
    # Explicit edge exports are intentionally removed: graph structure must be
    # inferred from evidence-bearing source documents by the project's graph builder.
    for old in (GRAPH / "nodes.csv", GRAPH / "edges.csv", GRAPH / "plant_topology.graphml"):
        old.unlink(missing_ok=True)

def make_static_ontology(assets: list[dict[str, str]]) -> None:
    entity_types = sorted({row["Type"] for row in assets})
    vendors = sorted({row.get("Manufacturer", "Unknown") for row in assets})
    locations = sorted({row.get("Location", "Unknown") for row in assets})
    ontology = """# Dataset entity vocabulary (schema guidance only)

This file lists entity categories and canonical identifiers for interpreting the
synthetic corpus. It intentionally defines **no relationships** between entities.
Relationships must be extracted only from explicit evidence in source documents.

## Entity categories

- Asset: equipment in the master asset register.
- Person: named operator, engineer, supervisor, or approver appearing in records.
- Vendor: supplier named in procurement correspondence.
- WorkOrder: maintenance request with a WO identifier.
- PurchaseOrder: procurement request with a PO identifier.
- Inspection: condition assessment with an INSP identifier.
- Incident: safety, quality, or operational event with an INC identifier.
- Document: email, log, procedure, telemetry report, audit, or permit.
- ComplianceStandard: reference standard named in static compliance material.

## Extraction guidance

Use only relationships supported by a sentence or record in the corpus. Mentioning
two identifiers in the same folder is not sufficient evidence of a relationship.
Preserve source document, date, exact supporting sentence, and any uncertainty.
"""
    write(GRAPH / "entity_ontology.md", ontology)
    write(STATIC / "Asset_Register" / "README.md", """# Asset register

`master_assets.csv` is the canonical synthetic equipment inventory used by the
two-month scenario. Asset descriptions and identifiers establish entity vocabulary;
this register intentionally contains no links to incidents, work orders, or people.
""")

def main() -> None:
    random.seed(SEED)
    assets = load_assets()
    reset_generated_records()
    make_static_ontology(assets)

    # Stable scenario cast and a small set of assets recur across independent records.
    by_type: dict[str, list[dict[str, str]]] = {}
    for row in assets:
        by_type.setdefault(row["Type"], []).append(row)
    pumps = by_type.get("Pump", assets)
    motors = by_type.get("Motor", assets)
    sensors = by_type.get("Sensor", assets)
    pump_a, pump_b = pumps[0], pumps[min(1, len(pumps)-1)]
    motor = motors[0]
    sensor = sensors[0]
    people = ["Maya Patel", "Ethan Brooks", "Nina Alvarez", "Omar Haddad"]

    # Two incident arcs are deliberately documented from multiple perspectives.
    # Cause is not asserted unless an authored record explicitly confirms it.
    event_specs = [
        {"day": 7, "asset": pump_a, "symptom": "rising vibration at the drive-end bearing",
         "reading": "4.8 mm/s", "wo": "WO-250308", "insp": "INSP-250308",
         "incident": "INC-250308", "po": "PO-250310", "part": "6308 C3 bearing kit",
         "vendor": "SKF Industrial Supply", "cause": "Bearing lubrication interval was exceeded; inspection also noted a restricted return line.",
         "status": "resolved"},
        {"day": 34, "asset": pump_b, "symptom": "intermittent seal leakage and pressure instability",
         "reading": "1.9 L/min leak rate", "wo": "WO-250404", "insp": "INSP-250404",
         "incident": "INC-250404", "po": "PO-250406", "part": "mechanical seal cartridge",
         "vendor": "Flowserve Service Parts", "cause": "The removed seal showed scoring. The inspection did not establish whether process contamination or installation alignment initiated the damage.",
         "status": "monitoring"},
    ]
    event_by_day = {event["day"]: event for event in event_specs}
    end = START + timedelta(days=DAYS-1)

    # Static standards and SOPs are made useful for retrieval without embedding
    # scenario-specific relationships in a graph export.
    write(STATIC / "Compliance" / "Synthetic_Data_Notice.md", f"""# Synthetic corpus notice

This is fictional training/evaluation material covering {START.isoformat()} through
{end.isoformat()}. Names, equipment history, readings, messages, and events are
fabricated and must not be treated as real operational or safety records.
""")

    for offset in range(DAYS):
        day = START + timedelta(days=offset)
        asset = (event_by_day[offset]["asset"] if offset in event_by_day else assets[offset % len(assets)])
        asset_id = asset["Asset_ID"]
        author = people[offset % len(people)]
        routine_value = round(2.0 + ((offset * 7) % 13) / 10, 1)
        anomaly = event_by_day.get(offset)
        if anomaly:
            telemetry_value = anomaly["reading"]
            log_text = (f"During the {('day' if offset % 2 == 0 else 'night')} shift, {asset_id} showed {anomaly['symptom']}. "
                        f"The local reading was {telemetry_value}. The operator reduced load and notified maintenance; no cause was confirmed at shift end.")
        else:
            telemetry_value = f"{routine_value} mm/s"
            log_text = (f"Routine round completed at {asset_id}. Drive-end vibration was {telemetry_value}; "
                        f"no abnormal noise, visible leakage, or process interruption was observed. Readings were entered in the daily telemetry record.")
        write(DYNAMIC / "Operator_Logs" / f"LOG-{day:%Y%m%d}.md",
              frontmatter(f"LOG-{day:%Y%m%d}", "OperatorLog", day, author, "Operations") +
              f"# Operator round — {asset_id}\n\n{log_text}\n")

        handover = (f"# Shift handover — {day.isoformat()}\n\n"
                    f"Outgoing operator: {author}. Incoming operator: {people[(offset+1)%len(people)]}.\n\n"
                    f"{asset_id} was checked at {day:%H:%M} local time. "
                    + (f"Open concern: {anomaly['symptom']} ({telemetry_value}); follow-up is recorded under {anomaly['wo']}. Keep the unit on reduced load pending maintenance inspection."
                       if anomaly else f"No open abnormal condition was reported for this round. Latest vibration entry was {telemetry_value}.") +
                    "\n\nNo other process change was recorded during this handover.")
        write(DYNAMIC / "Shift_Handovers" / f"HANDOVER-{day:%Y%m%d}.md",
              frontmatter(f"HANDOVER-{day:%Y%m%d}", "ShiftHandover", day, author, "Operations") + handover)

        # One daily, asset-tagged telemetry record in a separate file.
        write(DYNAMIC / "SCADA_Logs" / f"SCADA-{day:%Y%m%d}.csv",
              "timestamp,asset_id,tag,value,unit,quality\n" +
              f"{day.isoformat()}T06:00:00,{asset_id},DE_VIBRATION,{str(telemetry_value).split()[0]},mm/s,GOOD\n" +
              f"{day.isoformat()}T06:00:00,{asset_id},DISCHARGE_PRESSURE,{round(5.2+((offset%5)*0.1),1)},bar,GOOD")

        # Inspections every five days, plus event-day inspections.
        if offset % 5 == 0 or anomaly:
            inspection_id = anomaly["insp"] if anomaly else f"INSP-{day:%Y%m%d}"
            finding = (f"Observed {anomaly['symptom']} at {telemetry_value}. Unit was isolated for inspection; findings are preliminary."
                       if anomaly else f"Visual condition acceptable. Bearing temperature {58 + offset%9} C; vibration {telemetry_value}; seal area dry.")
            write(DYNAMIC / "Inspections" / f"{inspection_id}.md",
                  frontmatter(inspection_id, "Inspection", day, people[(offset+2)%len(people)], "Maintenance") +
                  f"# Condition inspection — {asset_id}\n\nInspection scope: bearing housing, coupling guard, seal area, and local pressure indication.\n\nFinding: {finding}\n\nRecommendation: " +
                  (f"Complete the checks described in {anomaly['wo']} before returning to normal load. No root cause is assigned by this inspection."
                   if anomaly else "Continue routine monitoring; repeat inspection if vibration exceeds the local alert limit of 4.5 mm/s."))

        if anomaly:
            write(EVENTS / f"EVT-{day:%Y%m%d}-maintenance-notice.md",
                  frontmatter(f"EVT-{day:%Y%m%d}", "EventNotice", day, "Control Room", "Operations") +
                  f"# Maintenance notification\n\nAt {day.isoformat()} 06:00, the control room recorded {anomaly['symptom']} on {asset_id} ({telemetry_value}). The shift operator requested an inspection. Work order {anomaly['wo']} was opened for assessment. At this time, the initiating cause is unknown.\n")
            write(DYNAMIC / "Work_Orders" / f"{anomaly['wo']}.md",
                  frontmatter(anomaly["wo"], "WorkOrder", day, "Nina Alvarez", "Maintenance", "In Progress") +
                  f"# Corrective maintenance request — {asset_id}\n\nReported condition: {anomaly['symptom']} ({telemetry_value}), first noted {day.isoformat()}. The inspection record {anomaly['insp']} describes the observed condition.\n\nScope: isolate equipment, inspect the affected assembly, document measurements, replace parts only after verification, and perform a controlled return-to-service check.\n\nParts planning: {anomaly['part']} may be required; confirm dimensions and stock before ordering.\n\nThe request does not assert that any supplier or prior work caused the condition.\n")
            # Distinct procurement artifact with dates and status; no edge list is emitted.
            po_day = START + timedelta(days=anomaly["day"]+2)
            write(DYNAMIC / "Purchase_Orders" / f"{anomaly['po']}.md",
                  frontmatter(anomaly["po"], "PurchaseOrder", po_day, "Procurement Desk", "Procurement", "Issued") +
                  f"# Purchase request — {anomaly['part']}\n\nRequested item: {anomaly['part']} for maintenance planning on {asset_id}.\nSupplier quoted: {anomaly['vendor']}.\nRequested delivery: {po_day + timedelta(days=10)}.\n\nThe requisition note cites maintenance request {anomaly['wo']} as the business context. Quantity: 1 kit. Delivery and compatibility are pending confirmation by stores and maintenance.\n")
            email = EmailMessage()
            email["Subject"] = f"Status request: {anomaly['po']} / {anomaly['wo']}"
            email["From"] = "maya.patel@example.invalid"
            email["To"] = "maintenance.supervisor@example.invalid"
            email["Date"] = datetime.combine(po_day, datetime.min.time()).strftime("%a, %d %b %Y 09:15:00 +0000")
            email.set_content(f"Hello,\n\nPlease confirm whether the {anomaly['part']} requested under {anomaly['po']} is compatible with {asset_id}, and share the latest delivery estimate. The maintenance team is tracking the condition under {anomaly['wo']}.\n\nWe have not confirmed a root cause and will keep the equipment status based on inspection findings. Please reply with any supplier constraints or substitute part details.\n\nRegards,\nMaya Patel\nMaintenance Planner")
            write(DYNAMIC / "Emails" / f"EMAIL-{anomaly['po']}-status-request.eml", email.as_string())

            # Independent incident report comes after investigation, and preserves uncertainty.
            incident_day = po_day + timedelta(days=3)
            write(DYNAMIC / "Incident_Reports" / f"{anomaly['incident']}.md",
                  frontmatter(anomaly["incident"], "IncidentReport", incident_day, "Ethan Brooks", "Reliability", anomaly["status"].title()) +
                  f"# Reliability event review — {asset_id}\n\n## Reported event\nOn {day.isoformat()}, operators reported {anomaly['symptom']}. The contemporaneous value was {telemetry_value}. The event notice and inspection record describe the initial observations.\n\n## Investigation finding\n{anomaly['cause']} This finding is limited to the evidence collected to date; it does not establish any additional causal chain.\n\n## Actions\nMaintenance request {anomaly['wo']} documents the inspection and corrective scope. Procurement record {anomaly['po']} documents the requested spare. A supervisor status email is filed separately.\n\n## Follow-up\n" + ("After replacement, conduct a no-load test and two hours of monitored operation before normal service. Reliability review remains open until trend data is reviewed."
                     if anomaly["status"] == "monitoring" else "Verify lubrication route, record post-maintenance vibration, and review the next seven days of telemetry before closing the action."))

            write(DYNAMIC / "Scanned_Documents" / f"PERMIT-{day:%Y%m%d}-{asset_id}.md",
                  frontmatter(f"PERMIT-{day:%Y%m%d}-{asset_id}", "PermitTranscription", day, "HSE Desk", "HSE", "Approved") +
                  f"# Work isolation permit transcription\n\nAsset identifier written on permit: {asset_id}. Permit issued for inspection activities under {anomaly['wo']}. Isolation point and zero-energy verification must be confirmed at the equipment before work. This transcription is synthetic and represents document text, not a real authorization.\n")

        # Two evidence-based audits spread over the period.
        if offset in (20, 50):
            aid = f"AUD-{day:%Y%m%d}"
            body = ("# Maintenance record sampling audit\n\nSampled recent condition records and work-order closeout notes. The sampled documents were checked for date, asset identifier, measured value, and responsible role. One record lacked a post-maintenance vibration value; the auditor requested that the responsible engineer add the measurement before closure. This audit did not determine equipment root cause."
                    if offset == 20 else "# Corrective-action follow-up audit\n\nReviewed the open reliability follow-up and the associated trend entries. The seal inspection records describe scoring but do not establish whether contamination or alignment initiated the damage. The auditor requested a documented alignment check and a review of process-fluid cleanliness before the action is closed.")
            write(DYNAMIC / "Audits" / f"{aid}.md", frontmatter(aid, "Audit", day, "Omar Haddad", "Quality") + body)

    # Corpus guide is an index to types and period, not an entity-relation file.
    write(BASE / "README.md", f"""# Industrial Intelligence Platform — synthetic two-month corpus

**Period:** {START.isoformat()} through {end.isoformat()} (60 consecutive days)  
**Purpose:** multi-document GraphRAG ingestion and retrieval demonstrations.  
**Data status:** wholly synthetic; no real plant, person, supplier, or incident is represented.

## Folder guide

- `Layer0_Static/`: asset vocabulary, procedures, OEM reference material, and standards.
- `Layer1_Events/`: event notices written at the time an anomaly was reported.
- `Layer2_Dynamic/`: independent records organized by source type: daily operator logs,
  shift handovers, telemetry CSVs, inspections, work orders, procurement, emails,
  permits, incident reviews, and audits.
- `Layer3_Graph/entity_ontology.md`: entity-type guidance only. No nodes/edges export is
  provided. Extract relationships from explicit statements in the documents.

## Scenario and evidence

Two maintenance events occur during the period. Their operator logs, telemetry,
inspection, work order, purchase request, email, permit transcription, and later review
are separate records. Shared identifiers and dates let retrieval connect them while
preserving each source's perspective. The second event intentionally retains uncertainty
about initiating cause. Routine records continue between incidents so the corpus is not
only a collection of failure documents.

All IDs are identifiers appearing in individual document text or metadata. Their mere
co-occurrence does not prove causality. Use the exact record statement as evidence.
""")
    print(f"Created synthetic corpus for {START} through {end} under {BASE}")
    for path in sorted((DYNAMIC / name for name in KINDS)):
        print(f"{path.relative_to(BASE)}: {sum(1 for f in path.iterdir() if f.is_file())} files")
    print("Layer3_Graph: entity_ontology.md only; no explicit graph edges exported")

if __name__ == "__main__":
    main()
