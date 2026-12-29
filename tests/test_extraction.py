"""Small real-format OSM fixture, independent of external downloads."""
import tempfile
import unittest
from pathlib import Path
from src.retail import extract_pbf

XML = '''<?xml version="1.0" encoding="UTF-8"?>
<osm version="0.6" generator="DorfBayes-test">
  <node id="1" lat="52.0" lon="13.0"><tag k="shop" v="supermarket"/><tag k="name" v="Lidl"/></node>
  <node id="2" lat="52.001" lon="13.001"><tag k="amenity" v="vending_machine"/><tag k="vending" v="eggs; milk"/></node>
  <node id="3" lat="52.002" lon="13.002"/>
  <node id="4" lat="52.002" lon="13.003"/>
  <node id="5" lat="52.003" lon="13.003"/>
  <node id="6" lat="52.003" lon="13.002"/>
  <node id="7" lat="52.004" lon="13.004"><tag k="amenity" v="vending_machine"/><tag k="vending" v="tickets"/></node>
  <node id="8" lat="52.005" lon="13.005"/>
  <node id="9" lat="52.005" lon="13.006"/>
  <node id="10" lat="52.006" lon="13.006"/>
  <node id="11" lat="52.006" lon="13.005"/>
  <way id="101"><nd ref="3"/><nd ref="4"/><nd ref="5"/><nd ref="6"/><nd ref="3"/><tag k="shop" v="bakery"/></way>
  <way id="102"><nd ref="8"/><nd ref="9"/><nd ref="10"/><nd ref="11"/><nd ref="8"/></way>
  <relation id="201"><member type="way" ref="102" role="outer"/><tag k="type" v="multipolygon"/><tag k="shop" v="supermarket"/><tag k="brand" v="REWE"/></relation>
</osm>'''
class ExtractionTest(unittest.TestCase):
    def test_osm_geometry_and_filter(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"fixture.osm"
            path.write_text(XML)
            rows,metadata=extract_pbf(path,"brandenburg")
            by_id={r["osm_key"]:r for r in rows}
            self.assertEqual(set(by_id),{"node/1","node/2","way/101","relation/201"})
            self.assertEqual(by_id["node/1"]["retailer"],"Lidl")
            self.assertEqual(by_id["relation/201"]["geometry_method"],"relation_bbox_center")
            self.assertAlmostEqual(by_id["way/101"]["latitude"],52.0025)
            self.assertEqual(metadata["parsed_rows"],4)
if __name__=="__main__": unittest.main()
