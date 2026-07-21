import urllib.request
import json

url = "http://127.0.0.1:8000/predict"
payload = {
    "umur_bulan": 24,
    "jenis_kelamin": "laki-laki",
    "berat_badan": 12.5,
    "tinggi_badan": 85.0,
    "lila": 14.0
}
data = json.dumps(payload).encode('utf-8')
req = urllib.request.Request(url, data=data, headers={'Content-Type': 'application/json'})

try:
    with urllib.request.urlopen(req, timeout=5) as response:
        print(f"Status Code: {response.status}")
        print(f"Response: {response.read().decode('utf-8')}")
except Exception as e:
    print(f"Error: {e}")
