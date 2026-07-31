import httpx
import logging

old_send = httpx.Client.send
def new_send(self, request, **kwargs):
    request.read()
    print(f"REQUEST URL: {request.url}")
    print(f"REQUEST BODY: {request.content}")
    resp = old_send(self, request, **kwargs)
    resp.read()
    print(f"RESPONSE BODY: {resp.content}")
    return resp

httpx.Client.send = new_send

client = httpx.Client()
client.get("http://example.com")
