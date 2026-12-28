(ns speech-emotion.network-test
  (:require [midje.sweet :refer :all]
            [speech-emotion.network :refer :all])
  (:import (org.bytedeco.pytorch Conv2dImpl BatchNorm2dImpl
                                 BatchNormOptions)
           (org.bytedeco.javacpp LongPointer)))

(def x [[-1.0 -1.0] [1.0 1.0]])

(defn numbers
  "Long tensor to a vector."
  [tensor]
  (mapv #(.item_long (.narrow tensor 0 % 1)) (range (.numel tensor))))

(facts "about float-tensor"
       (let [t (float-tensor [[1 2 3] [4 5 6]])]
         [(.size t 0) (.size t 1)] => [2 3]
         (.item_float (.sum t))    => 21.0))

(facts "about long-tensor"
       (numbers (long-tensor [3 1 2])) => [3 1 2])

(facts "about tensor->rows"
       (tensor->rows (float-tensor [[1 2 3] [4 5 6]])) => [[1.0 2.0 3.0] [4.0 5.0 6.0]])

(facts "about forward"
       (let [p (.exp (forward (make-network 2 4 3) (float-tensor [[1.0 2.0] [3.0 4.0]])))]
         [(.size p 0) (.size p 1)] => [2 3]
         (.item_float (.sum p))    => (roughly 2.0 1e-5)))

(facts "about conv-block"
       (let [block {:conv (Conv2dImpl. 1 2 (LongPointer. (long-array [3 3])))
                    :norm (BatchNorm2dImpl. (BatchNormOptions. 2))}
             image (.reshape (float-tensor [(repeat 80 1.0)]) (long-array [1 1 10 8]))
             maps (conv-block image block)]
         (map #(.size maps %) (range 4)) => [1 2 4 3]))

(facts "about train! and probabilities"
       (let [network (make-network 2 8 2)
             losses (train! network (float-tensor x) (long-tensor [0 1]) 200 0.05)]
         (count losses)                    => 200
         (< (last losses) (first losses))  => true
         (map #(reduce + %) (probabilities network (float-tensor x)))
         => (just [(roughly 1.0 1e-5) (roughly 1.0 1e-5)])
         (map #(> (first %) 0.5) (probabilities network (float-tensor x))) => [true false]))

(facts "about train! with report"
       (train! (make-network 2 4 2) (float-tensor x) (long-tensor [0 1]) 3 0.05 (constantly :x))
       => [:x :x :x])

(facts "about batches"
       (batches 5 nil)                           => [nil]
       (map #(.numel %) (batches 5 2))           => [2 2 1]
       (sort (mapcat numbers (batches 5 2))) => [0 1 2 3 4])

(facts "about training-loss"
       (let [loss-with (fn [network]
                         (.item_float (training-loss (assoc network :layers identity)
                                                     (float-tensor [[10.0 0.0]])
                                                     (long-tensor [0]))))]
         (loss-with {})               => (roughly 0.0 1e-3)
         (loss-with {:smoothing 0.1}) => (roughly 0.5 1e-3)))

(facts "about make-optimizer"
       (let [last-loss (fn [weight-decay]
                         (set-seed! 1)
                         (peek (train! (assoc (make-network 2 8 2) :weight-decay weight-decay)
                                       (float-tensor x) (long-tensor [0 1]) 200 0.05)))]
         (last-loss 0.0)  => (roughly 0.0 0.05)
         (last-loss 10.0) => #(> % 0.2)))

(facts "about step!"
       (let [network (assoc (make-network 2 4 2) :smoothing 0.5)
             optimizer (make-optimizer network 0.05)
             before (.item_float (training-loss network (float-tensor x) (long-tensor [0 1])))]
         (step! network optimizer (float-tensor x) (long-tensor [0 1]) nil) => (roughly before 1e-5)
         (step! network optimizer (float-tensor x) (long-tensor [0 1]) (long-tensor [1])) => pos?))

(facts "about random-below"
       (every? #(<= 0 % 4) (repeatedly 50 #(random-below 5))) => true)

(facts "about augment"
       (set-seed! 1)
       (let [images (augment 40 12 (float-tensor (repeat 8 (repeat 480 1.0))))
             sums (map #(.item_float (.sum (.narrow images 0 % 1))) (range 8))]
         (map #(.size images %) (range 3)) => [8 40 12]
         (every? #(<= 40.0 % 480.0) sums)  => true
         (< 1 (count (distinct sums)))     => true))

(facts "about make-cnn"
       (set-seed! 1)
       (let [network (make-cnn 60 50 2)
             images (float-tensor [(repeat 3000 -1.0) (repeat 3000 1.0)])
             losses (train! network images (long-tensor [0 1]) 60 0.01)
             p (.exp (forward network images))]
         [(.size p 0) (.size p 1)]        => [2 2]
         (< (last losses) (first losses)) => true
         (map #(> (first %) 0.5) (probabilities network images)) => [true false]))

(facts "about chunks"
       (map #(.size % 0) (chunks (long-tensor (range 250)))) => [120 120 10]
       (mapcat numbers (chunks (long-tensor (range 250))))   => (range 250))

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

(facts "about loss and probabilities in chunks"
       (let [network {:module (:module (make-network 1 1 1)) :layers identity}
             rows (repeatedly 250 #(vector (rand) (rand)))
             x (float-tensor rows)]
         (count (probabilities network x)) => 250
         (loss network x (long-tensor (repeat 250 0)))
         => (roughly (/ (reduce + (map #(- (Math/log (first %))) (probabilities network x))) 250) 1e-4)))