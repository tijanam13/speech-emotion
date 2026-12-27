(ns speech-emotion.network-test
  (:require [midje.sweet :refer :all]
            [speech-emotion.network :refer :all])
  (:import (org.bytedeco.pytorch Adam AdamOptions Conv2dImpl)
           (org.bytedeco.javacpp LongPointer)))

(def x [[-1.0 -1.0] [1.0 1.0]])

(facts "about float-tensor"
       (let [t (float-tensor [[1 2 3] [4 5 6]])]
         [(.size t 0) (.size t 1)] => [2 3]
         (.item_float (.sum t))    => 21.0))

(facts "about long-tensor and tensor->vec"
       (tensor->vec (long-tensor [3 1 2])) => [3 1 2])

(facts "about forward"
       (let [p (.exp (forward (make-network 2 4 3) (float-tensor [[1.0 2.0] [3.0 4.0]])))]
         [(.size p 0) (.size p 1)] => [2 3]
         (.item_float (.sum p))    => (roughly 2.0 1e-5)))

(facts "about conv-block"
       (let [conv (Conv2dImpl. 1 2 (LongPointer. (long-array [3 3])))
             image (.reshape (float-tensor [(repeat 80 1.0)]) (long-array [1 1 10 8]))
             maps (conv-block conv image)]
         (map #(.size maps %) (range 4)) => [1 2 4 3]))

(facts "about train! and predict"
       (let [network (make-network 2 8 2)
             losses (train! network (float-tensor x) (long-tensor [0 1]) 200 0.05)]
         (count losses)                    => 200
         (< (last losses) (first losses))  => true
         (predict network (float-tensor x)) => [0 1]))

(facts "about train! with report"
       (train! (make-network 2 4 2) (float-tensor x) (long-tensor [0 1]) 3 0.05 (constantly :x))
       => [:x :x :x])

(facts "about batches"
       (batches 5 nil)                           => [nil]
       (map #(.numel %) (batches 5 2))           => [2 2 1]
       (sort (mapcat tensor->vec (batches 5 2))) => [0 1 2 3 4])

(facts "about step!"
       (let [network (make-network 2 4 2)
             optimizer (Adam. (.parameters (:module network)) (AdamOptions. 0.05))
             before (loss network (float-tensor x) (long-tensor [0 1]))]
         (step! network optimizer (float-tensor x) (long-tensor [0 1]) nil) => (roughly before 1e-5)
         (step! network optimizer (float-tensor x) (long-tensor [0 1]) (long-tensor [1])) => pos?))

(facts "about random-below"
       (every? #(<= 0 % 4) (repeatedly 50 #(random-below 5))) => true)

(facts "about augment"
       (set-seed! 1)
       (let [ones (float-tensor (repeat 2 (repeat 400 1.0)))
             images (augment 40 10 ones)]
         (map #(.size images %) (range 3)) => [2 40 10]
         (.item_float (.sum images))       => 120.0
         (.item_float (.sum ones))         => 800.0))

(facts "about make-cnn"
       (set-seed! 1)
       (let [network (make-cnn 14 10 2)
             images (float-tensor [(repeat 140 -1.0) (repeat 140 1.0)])
             losses (train! network images (long-tensor [0 1]) 100 0.01)
             p (.exp (forward network images))]
         [(.size p 0) (.size p 1)]        => [2 2]
         (< (last losses) (first losses)) => true
         (predict network images)         => [0 1]))

(facts "about loss"
       (let [network (make-network 2 8 2)
             before (loss network (float-tensor x) (long-tensor [0 1]))]
         (train! network (float-tensor x) (long-tensor [0 1]) 200 0.05)
         (< (loss network (float-tensor x) (long-tensor [0 1])) before) => true))

(facts "about set-seed!"
       (let [losses (fn []
                      (set-seed! 7)
                      (train! (make-network 2 4 2) (float-tensor x) (long-tensor [0 1]) 5 0.05))]
         (losses) => (losses)))