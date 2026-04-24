import urllib.request
import json
import time

while True:
    try:
        resp = json.loads(urllib.request.urlopen("http://localhost:8000/training_status").read())
        print(resp)
        if not resp["is_training"]:
            break
    except Exception as e:
        print("Error:", e)
    time.sleep(5)

# After done, get accuracy
try:
    acc_url = "http://localhost:8000/accuracy"
    acc = json.loads(urllib.request.urlopen(acc_url).read())
    print("\nFinal Accuracy:", acc)
except Exception as e:
    print("Could not get accuracy:", e)
