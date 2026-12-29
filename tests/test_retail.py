import unittest
from src.retail import classify, brand, make_row, merge_rows, flag_duplicates, source_url

class RetailTests(unittest.TestCase):
    def test_categories(self):
        self.assertEqual(classify({"shop":"supermarket"}), ("supermarket","full_basket_proxy"))
        self.assertEqual(classify({"shop":"bakery"})[0], "specialist_food")
        self.assertEqual(classify({"amenity":"vending_machine","vending":"eggs; milk"})[0], "food_vending")
        self.assertIsNone(classify({"amenity":"vending_machine","vending":"tickets"}))
        self.assertIsNone(classify({"shop":"clothes"}))
        self.assertEqual(classify({"shop":"kiosk"})[1],"uncertain")
    def test_brand(self):
        self.assertEqual(brand({"name":"REWE To Go"})[0],"REWE To Go")
        self.assertEqual(brand({"brand":"ALDI Süd"})[0], "ALDI Süd")
        self.assertEqual(brand({"name":"Netto"})[0], "Netto (unspecified)")
        self.assertEqual(brand({"name":"Local bakery"})[0], "Other / unclassified")
    def test_merge_and_duplicate(self):
        a=make_row("node",1,{"shop":"supermarket","name":"REWE"},52.0,13.0,"mapped_point","berlin")
        b=make_row("node",1,{"shop":"supermarket","name":"REWE"},52.0,13.0,"mapped_point","brandenburg")
        c=make_row("way",2,{"shop":"supermarket","name":"REWE"},52.00001,13.0,"way_bbox_center","berlin")
        rows=merge_rows([[a,b],[c]])
        self.assertEqual(len(rows),2)
        self.assertEqual(rows[0]["source_extracts"],"berlin;brandenburg")
        self.assertEqual(flag_duplicates(rows),2)
        self.assertIn("way/2",rows[0]["duplicate_review"])
    def test_vending_not_duplicate(self):
        a=make_row("node",1,{"amenity":"vending_machine","vending":"eggs","name":"Farm eggs"},52.,13.,"mapped_point","berlin")
        b=make_row("way",2,{"amenity":"vending_machine","vending":"eggs","name":"Farm eggs"},52.,13.,"way_bbox_center","berlin")
        self.assertEqual(flag_duplicates([a,b]),0)
    def test_access(self):
        a=make_row("node",1,{"shop":"supermarket","access":"private"},52.,13.,"mapped_point","berlin")
        self.assertTrue(a["restricted_access"])
        b=make_row("node",2,{"shop":"supermarket","access":"customers"},52.,13.,"mapped_point","berlin")
        self.assertFalse(b["restricted_access"])
    def test_url(self):
        self.assertTrue(source_url("germany").endswith("germany-latest.osm.pbf"))
        with self.assertRaises(ValueError): source_url("fake")
if __name__ == "__main__": unittest.main()
