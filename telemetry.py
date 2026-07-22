import time
import logging
from functools import wraps
import json

# Setup a dedicated logger for performance
perf_logger = logging.getLogger("performance")
perf_logger.setLevel(logging.INFO)




def log_latency(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.perf_counter()
        result = func(*args, **kwargs)
        duration = time.perf_counter() - start_time

        # Save to JSON for the demo dashboard
        with open("latency_metrics.json", "a") as f:
            json.dump({"function": func.__name__, "seconds": duration}, f)
            f.write("\n")
        return result

    return wrapper
