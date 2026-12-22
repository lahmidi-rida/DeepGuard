"""Loopback-only demonstration of online scoring. State is reset on restart."""
import json
import math
from collections import deque
from http.server import BaseHTTPRequestHandler, HTTPServer
from time import monotonic
from engine import History
from drift import psi
from research import ROOT, sample, models, split, choose

HOST = "127.0.0.1"
PORT = 8788


class Monitor:
    def __init__(self):
        X,y,_,_ = sample(ROOT/"sample.csv")
        a,b = split(y)
        self.model = models()["Random forest"].fit(X[:a],y[:a])
        self.cut = choose(y[a:b],self.model.predict_proba(X[a:b])[:,1])[0]/100
        self.reference=self.model.predict_proba(X[a:b])[:,1].tolist()
        self.recent=deque(maxlen=200)
        self.history = History()
        self.events = deque(maxlen=20)
        self.start = monotonic()

    def score(self,record):
        user,amount,device = (record[k] for k in ("account","amount","device"))
        if (not isinstance(user,str) or not 1<=len(user.strip())<=40
            or type(amount) not in (float,int) or not .01<=amount<=100000000
            or type(device)!=int or not 0<=device<=999999):
            raise ValueError("Invalid fields")
        t = int(monotonic()-self.start)
        x = self.history.extract(t,user,amount,device)
        score = float(self.model.predict_proba([x])[0,1])
        event = [t,user,amount,score,score>=self.cut]
        self.recent.append(score)
        self.events.append(event)
        return event


class Handler(BaseHTTPRequestHandler):
    def reply(self,content,mime="application/json"):
        self.send_response(200)
        self.send_header("Content-Type",mime+"; charset=utf-8")
        self.send_header("Content-Length",str(len(content)))
        self.send_header("Cache-Control","no-store")
        self.send_header("X-Frame-Options","DENY")
        self.end_headers()
        self.wfile.write(content)

    def local(self):
        host = self.headers.get("Host")
        return (host in (f"{HOST}:{PORT}",f"localhost:{PORT}") and
                self.headers.get("Origin","http://"+host)=="http://"+host)

    def do_GET(self):
        if not self.local():
            return self.send_error(403)
        if self.path=="/":
            return self.reply((ROOT/"sample-report/index.html").read_bytes(),"text/html")
        if self.path=="/config":
            return self.reply(json.dumps({"cut":self.server.monitor.cut}).encode())
        if self.path=="/drift":
            m=self.server.monitor
            return self.reply(json.dumps(dict(count=len(m.recent),
                psi=psi(m.reference,m.recent) if len(m.recent)>=50 else None)).encode())
        if self.path=="/events":
            return self.reply(json.dumps(list(self.server.monitor.events)).encode())
        self.send_error(404)

    def do_POST(self):
        if not self.local() or self.path!="/score" or self.headers.get_content_type()!="application/json":
            return self.send_error(403)
        try:
            length = int(self.headers.get("Content-Length",0))
            if not 1<=length<=2048:
                raise ValueError()
            record = json.loads(self.rfile.read(length))
            event = self.server.monitor.score(record)
        except (TypeError,ValueError,KeyError):
            return self.send_error(400)
        self.reply(json.dumps(event).encode())


if __name__=="__main__":
    with HTTPServer((HOST,PORT),Handler) as server:
        server.monitor = Monitor()
        print(f"Open http://{HOST}:{PORT}",flush=True)
        server.serve_forever()
