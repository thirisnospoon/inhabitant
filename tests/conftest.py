import os

# Night sleep follows the real clock; API tests must not depend on the time of day.
os.environ.setdefault("CHARACTER_SLEEP", "0")
