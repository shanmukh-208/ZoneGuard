import unittest
import numpy as np
import cv2
from detector_tracker import person_candidates, align_empty_reference


class DetectorGuardTests(unittest.TestCase):
    def test_small_camera_shift_and_brightness_do_not_create_foreground(self):
        rng=np.random.default_rng(7)
        reference=rng.integers(30,200,(120,160,3),dtype=np.uint8)
        frame=cv2.warpAffine(reference,np.float32([[1,0,3],[0,1,2]]),(160,120),borderMode=cv2.BORDER_REPLICATE)
        frame=np.clip(frame.astype(float)+10,0,255).astype(np.uint8)
        aligned=align_empty_reference(reference,frame)
        self.assertIsNotNone(aligned)
        boxes,_=person_candidates([[20,20,90,100,.9,0]],frame,aligned)
        self.assertEqual(len(boxes),0)

    def test_vehicle_classes_are_never_forwarded(self):
        frame=np.zeros((120,160,3),np.uint8)
        boxes,_=person_candidates([[10,10,50,80,.9,3],[70,10,100,100,.8,0]],frame)
        self.assertEqual(len(boxes),1)
        self.assertEqual(boxes[0,5],0)

    def test_nested_duplicate_keeps_stronger_box(self):
        frame=np.zeros((120,160,3),np.uint8)
        boxes,counts=person_candidates([[10,10,60,110,.9,0],[12,12,58,108,.6,0]],frame)
        self.assertEqual(len(boxes),1)
        self.assertEqual(counts['duplicate_rejections'],1)

    def test_adjacent_people_remain_separate(self):
        frame=np.zeros((120,160,3),np.uint8)
        boxes,_=person_candidates([[10,10,60,110,.9,0],[55,10,105,110,.8,0]],frame)
        self.assertEqual(len(boxes),2)

    def test_unchanged_background_false_person_is_rejected(self):
        frame=np.full((120,160,3),70,np.uint8)
        boxes,counts=person_candidates([[10,10,60,110,.9,0]],frame,frame.copy())
        self.assertEqual(len(boxes),0)
        self.assertEqual(counts['reference_rejections'],1)

    def test_stationary_new_person_stays_different_from_reference(self):
        reference=np.zeros((120,160,3),np.uint8)
        current=reference.copy(); current[10:110,10:60]=200
        for _ in range(3):
            boxes,_=person_candidates([[10,10,60,110,.9,0]],current,reference)
            self.assertEqual(len(boxes),1)


if __name__=='__main__': unittest.main()
