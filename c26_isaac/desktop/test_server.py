"""Quick test for LocateAnything server."""
import socket, struct, json, base64, time
from PIL import Image, ImageDraw
import io

sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
sock.settimeout(120)
sock.connect(("localhost", 5555))
print("Connected, sending test image...")

img = Image.new("RGB", (640, 480), (200, 200, 200))
draw = ImageDraw.Draw(img)
draw.rectangle([200, 150, 400, 350], fill=(255, 0, 0))

buf = io.BytesIO()
img.save(buf, format="JPEG", quality=80)
img_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

req = {"target": "red square", "image_base64": img_b64}
data = json.dumps(req).encode("utf-8")
sock.sendall(struct.pack(">I", len(data)) + data)
print("Request sent, waiting for response...")

t0 = time.time()
len_bytes = sock.recv(4)
length = struct.unpack(">I", len_bytes)[0]
resp_bytes = b""
while len(resp_bytes) < length:
    resp_bytes += sock.recv(length - len(resp_bytes))
elapsed = time.time() - t0

result = json.loads(resp_bytes.decode("utf-8"))
print(f"Done in {elapsed:.1f}s")
print(f"found={result.get('found')}, center={result.get('center')}, bbox={result.get('bbox')}")
sock.close()
