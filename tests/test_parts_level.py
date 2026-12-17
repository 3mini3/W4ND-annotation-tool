from unittest.mock import patch
from zipfile import ZipFile
import io, unittest
import numpy as np
from PIL import Image
from src.sam3_annotation_tool import parts_level as p


class PartsTest(unittest.TestCase):
    def setUp(self):
        self.photo = Image.new("RGB",(120,90),"white")
        a,b = [np.zeros((90,120,3),np.uint8) for _ in range(2)]
        for i,x in enumerate([5,35,79]):
            a[10:70,x:x+30] = [(255,164,0),(10,30,240),(251,164,0)][i]
            b[10:25,x:x+30] = (2,240,0)
            b[25:70,x:x+30] = (246,4,8)
        self.a,self.b=map(Image.fromarray,(a,b))

    def test_separate_and_roundtrip(self):
        _,data,path=p.export(self.photo,self.a,self.b)
        self.assertEqual(len(data["instances"]),3)
        self.assertIn('leaf_crosses_boundary',data['instances'][0]['flags'])
        with ZipFile(path) as z:
            masks=[np.array(Image.open(io.BytesIO(z.read(f"{name}.png"))))>0 for name in ["1","1-1","1-2","3"]]
            self.assertTrue(np.array_equal(masks[0],masks[1]|masks[2]))
            self.assertFalse((masks[0]&masks[3]).any())
            self.assertFalse((masks[1]&masks[2]).any())

    def test_resize_opt_in_and_bad_ratio(self):
        with self.assertRaises(ValueError): p.decode(self.photo,self.a.resize((12,9)),self.b)
        twice=self.a.resize((240,180),Image.Resampling.NEAREST)
        self.assertEqual(len(p.decode(self.photo,twice,self.b,True)[-1]["instances"]),3)
        with self.assertRaises(ValueError): p.decode(self.photo,self.a.resize((13,9)),self.b,True)

    def test_no_flesh_and_no_id_reuse(self):
        self.b.paste("green",(35,10,65,70))
        self.b.putpixel((45,35),(255,0,0))
        data=p.decode(self.photo,self.a,self.b)[-1]
        self.assertEqual([o["id"] for o in data["instances"]],[1,3])
        self.assertEqual(data["unassigned"][0]["candidate"],2)

    def test_reject_blank_and_shift(self):
        with self.assertRaises(ValueError): p.decode(self.photo,self.a,Image.new('RGB',self.a.size))
        with self.assertRaises(ValueError): p.decode(self.photo,self.a,self.b.transform(
            self.b.size,Image.Transform.AFFINE,(1,0,0,0,1,45)))

    @patch('src.sam3_annotation_tool.nanobanana.api_key',return_value='mock')
    @patch.object(p,'_request')
    def test_opt_in_and_no_retry(self,request,key):
        with self.assertRaises(ValueError): list(p.generate_draft(self.photo,False))
        request.assert_not_called()
        request.side_effect=[self.a,RuntimeError("no")]
        with self.assertRaises(RuntimeError): list(p.generate_draft(self.photo,True))
        self.assertEqual(request.call_count,2)

    @patch('src.sam3_annotation_tool.nanobanana.api_key',return_value='mock')
    @patch.object(p,'_request')
    def test_ui_generate(self,request,key):
        request.side_effect=[self.a,self.b]
        result=list(p.generate_draft(self.photo,True))[-1]
        self.assertEqual(result[3]['instances'][0]['parts'][0]['id'],'1-1')
        self.assertEqual(request.call_count,2)

if __name__=="__main__": unittest.main()
