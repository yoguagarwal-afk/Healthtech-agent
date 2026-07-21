"""Healthcare Q&A agent package."""

import logging

# Stay quiet until an entrypoint calls configure_logging(). Stops the "No
# handlers" warning and keeps us silent inside a host that owns logging.
logging.getLogger("agent").addHandler(logging.NullHandler())
