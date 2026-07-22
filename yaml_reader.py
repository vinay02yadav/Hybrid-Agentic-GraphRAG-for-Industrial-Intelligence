import yaml
import os


class YamlConfigReader:
    def __init__(self, yaml_file_path):
        self.yaml_file_path = yaml_file_path
        self.config = self._load_yaml()

    def _load_yaml(self):
        # Prevent crash if file is missing
        if not os.path.exists(self.yaml_file_path):
            return {}

        try:
            with open(self.yaml_file_path, "rb") as f:
                raw = f.read()
            clean_text = raw.decode("utf-8", errors="ignore")
            data = yaml.safe_load(clean_text)
            # Prevent crash if file is completely empty
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def get_prompt_template(self, template_name):
        return self.config.get("prompt_templates", {}).get(template_name, None)

    def get(self, variable_name):
        return self.config.get(variable_name, None)
