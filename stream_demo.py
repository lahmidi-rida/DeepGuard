"""Send a bounded sample stream to a running local monitor."""
from urllib.request import Request,urlopen
import json,time
from engine import stream
if __name__=='__main__':
    for t,u,a,d,_ in stream(100):
        body=json.dumps(dict(account=str(u),amount=a if t<50 else 5*a,device=d)).encode()
        with urlopen(Request("http://127.0.0.1:8788/score",body,{"Content-Type":"application/json"}),timeout=5) as r:
            json.load(r)
        time.sleep(.15)
