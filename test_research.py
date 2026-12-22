import tempfile
import json
import threading
import unittest
from pathlib import Path
from urllib.request import Request,urlopen
from urllib.error import HTTPError
from http.server import HTTPServer
import numpy as np
from research import ROOT,choose,metrics,split,explain,sample,models,creditcard
from monitor import Monitor,Handler


class Tests(unittest.TestCase):
    def test_cutoff_and_cost(self):
        y=np.array([0,0,1,1])
        p=np.array([.10,.3,.2,.8])
        self.assertEqual(choose(y,p),(11,1))
        self.assertEqual(metrics(y,p,20)["tp"],2)
        self.assertEqual(metrics(y,p,31)["cost"],8)

    def test_chronology(self):
        X,y,rows,names=sample(ROOT/"sample.csv")
        self.assertEqual(split(y),(3600,4800))
        self.assertEqual(len(X[0]),6)
        self.assertEqual(sum(y[4800:]),49)
        with self.assertRaises(ValueError):
            split(np.zeros(100))

    def test_exact_contributions(self):
        X,y,_,_=sample(ROOT/"sample.csv")
        model=models()["Logistic regression"].fit(X[:3600],y[:3600])
        e=explain(model,X[:12],X[-1])
        self.assertAlmostEqual(e["base"]+sum(e["effects"]),model.predict_proba(X[-1:])[0,1],places=10)

    def test_source_adapter(self):
        try:
            import pandas
        except ImportError:
            self.skipTest("Optional pandas absent")
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/"test.csv"
            keys=["Time"]+[f"V{i}" for i in range(1,29)]+["Amount","Class"]
            p.write_text(",".join(keys)+"\n2,"+"1,"*28+"8,1\n1,"+"0,"*28+"0,0\n")
            X,y,rows,names=creditcard(p)
            self.assertEqual(X.shape,(2,29))
            self.assertEqual(y.tolist(),[0,1])
            self.assertEqual(rows[0][0],1)
            self.assertNotIn("class",names)

    def test_live_api(self):
        server=HTTPServer(("127.0.0.1",0),Handler)
        self.addCleanup(server.server_close)
        server.monitor=Monitor()
        threading.Thread(target=server.serve_forever,daemon=True).start()
        self.addCleanup(server.shutdown)
        url="http://127.0.0.1:"+str(server.server_port)
        def send(amount):
            payload=json.dumps(dict(account="demo",amount=amount,device=1)).encode()
            req=Request(url+"/score",payload,{"Host":"127.0.0.1:8788","Content-Type":"application/json"})
            with urlopen(req,timeout=4) as response:
                return json.load(response)
        event=send(200)
        self.assertEqual(event[4],event[3]>=server.monitor.cut)
        with self.assertRaises(HTTPError) as error:
            send(-1)
        self.assertEqual(error.exception.code,400)
        self.assertEqual(len(server.monitor.events),1)

    def test_saved_scores(self):
        summary=json.loads((ROOT/"sample-report/metrics.json").read_text())
        self.assertEqual(summary["source"],"Synthetic sample")
        best=min(summary["models"],key=lambda m:m["validationCost"])
        self.assertEqual(summary["models"][summary["default"]],best)
        for m in summary["models"]:
            self.assertEqual(m["tp"]+m["fp"]+m["tn"]+m["fn"],1200)


class Drift(unittest.TestCase):
    def test_shift(self):
        from drift import psi
        self.assertEqual(psi([.1]*100,[.1]*100),0)
        self.assertGreater(psi([.1]*100,[.8]*100),1)
