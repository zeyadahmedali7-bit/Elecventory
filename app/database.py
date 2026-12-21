import os
from pymongo import MongoClient

MONGO_URI = os.getenv("MONGO_URI")
if not MONGO_URI:
    raise RuntimeError("Set the MONGO_URI environment variable (see .env.example).")

client = MongoClient(MONGO_URI)

# database name
db = client["InventoryDB"]

# collections' names
users_collection = db["users"]
data_collection = db["data"]
models_collection = db["models"]
predictions_collection = db["predictions"]