import os
from dotenv import load_dotenv
from sentinelhub import SHConfig

# Load variables from .env (searches from current dir up to root)
load_dotenv()

def get_config():
    config = SHConfig()
    config.sh_client_id = os.getenv("SH_CLIENT_ID")
    config.sh_client_secret = os.getenv("SH_CLIENT_SECRET")
    config.instance_id = os.getenv("SH_INSTANCE_ID")

    if not config.sh_client_id or not config.sh_client_secret or not config.instance_id:
        raise ValueError("❌ Sentinel Hub credentials not found. Please set SH_CLIENT_ID, SH_CLIENT_SECRET, and SH_INSTANCE_ID in your .env file.")
    
    return config
