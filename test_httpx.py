import logging
import asyncio
from google.genai import types, Client

logging.basicConfig(level=logging.DEBUG)

client = Client() # Needs config?
print("Done")
