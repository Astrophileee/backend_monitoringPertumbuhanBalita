import urllib.request
import json

url = "http://127.0.0.1:8000/predict"
def test_predict(jk):
    payload = {
        "umur_bulan": 6,
        "jenis_kelamin": jk,
        "berat_badan": 2.0,
        "tinggi_badan": 40.0,
        "lila": 13.0
    }
    data = json.dumps(payload).encode('utf-8')
    req = urllib.request.Request(url, data=data, headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=5) as response:
        print(f"{jk}: {response.read().decode('utf-8')}")

test_predict("laki-laki")
test_predict("perempuan")
