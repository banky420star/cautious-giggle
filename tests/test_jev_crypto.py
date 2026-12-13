import unittest
from unittest.mock import patch
from Python.jev_crypto import *

def sample(n=250):
    return [Bar(1700000000+i*300,100.,101.,99.,100.,100.) for i in range(n)]

def signal():
    return Signal("momentum",1,2.,5.)

class JevCryptoTest(unittest.TestCase):
    def test_validate(self):
        b=sample(); validate(b,300)
        b[210]=b[209]
        with self.assertRaises(ValueError): validate(b,300)

    def test_reject_nonfinite(self):
        b=sample(); b[210]=Bar(b[210].time,100,101,99,float("nan"),100)
        with self.assertRaises(ValueError): validate(b,300)

    def test_risk(self):
        c=Settings()
        q=size(10000,100,2,c)
        self.assertLessEqual(q*100,3500)
        self.assertLessEqual(q*(2+(.0004*202)),50)
        with self.assertRaises(ValueError): Settings(risk=.02)

    def test_flat(self):
        r=replay(sample(),300,Settings(),200)
        self.assertEqual(r["trade_count"],0)
        self.assertEqual(r["net_pnl"],0)

    def test_next_bar_and_stop_priority(self):
        b=sample(205)
        b[201]=Bar(b[201].time,100,106,97,100,100)
        with patch("Python.jev_crypto.candidates",side_effect=[[signal()],[],[],[]]):
            r=replay(b,300,Settings(),200)
        t=r["trades"][0]
        self.assertEqual(t["entry_time"],b[201].time)
        self.assertEqual(t["reason"],"stop")
        self.assertEqual(t["exit"],98)
        self.assertLess(t["pnl"],0)

    def test_gap_stop(self):
        b=sample(205)
        b[202]=Bar(b[202].time,90,91,89,90,100)
        with patch("Python.jev_crypto.candidates",side_effect=[[signal()],[],[],[]]):
            r=replay(b,300,Settings(),200)
        self.assertEqual(r["trades"][0]["exit"],90)

    def test_model_identity_and_budget(self):
        def ok(payload):
            self.assertEqual(payload["model"],MODEL)
            self.assertEqual(set(payload["state"]),{"features","candidates"})
            return {"model":RESOLVED,"answers":{"direction":{"choice":"momentum"}}}
        j=Jev("fake",1,ok)
        self.assertEqual(j.choose({"atr":2.},[signal()]),signal())
        self.assertIsNone(j.choose({"atr":2.},[signal()]))
        self.assertEqual(len(j.audit),1)

    def test_wrong_model(self):
        j=Jev("fake",1,lambda _:{"model":"other","answers":{"direction":{"choice":"momentum"}}})
        self.assertIsNone(j.choose({},[signal()]))
        self.assertEqual(j.audit[0]["status"],"error")

    def test_model_cannot_invent_trade(self):
        j=Jev("fake",1,lambda _:{"model":MODEL,"answers":{"direction":{"choice":"short"}}})
        self.assertIsNone(j.choose({},[signal()]))

    def test_no_lookahead(self):
        b=sample(250)
        self.assertEqual(features(b[:201]),features(b[:201]))
        b[220]=Bar(b[220].time,100,1000,90,500,100)
        self.assertEqual(features(b[:201]),features(sample(201)))

    def test_provider_timeout(self):
        def fail(_): raise TimeoutError()
        j=Jev("fake",1,fail)
        self.assertIsNone(j.choose({},[signal()]))
        self.assertEqual(j.audit[0]["error_type"],"TimeoutError")

if __name__=="__main__":
    unittest.main()
