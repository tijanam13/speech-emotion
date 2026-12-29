(ns speech-emotion.network
  "Neural networks with LibTorch."
  (:require [clojure.string :as str])
  (:import (org.bytedeco.javacpp LongPointer PointerScope)
           (org.bytedeco.pytorch AbstractTensor Module LinearImpl Conv2dImpl
                                 BatchNorm2dImpl BatchNormOptions DropoutImpl
                                 AdamW AdamWOptions CrossEntropyLossOptions
                                 NoGradGuard)
           (org.bytedeco.pytorch.global torch)))

(defn set-seed!
  "Fixed random seed, so training gives the same result."
  [seed]
  (torch/manual_seed (long seed)))

(defn float-tensor
  "Rows to a float tensor, copied once."
  [rows]
  (let [cols (count (first rows))
        data (float-array (* (count rows) cols))]
    (doseq [[i row] (map-indexed vector rows)]
      (System/arraycopy (float-array row) 0 data (* i cols) cols))
    (AbstractTensor/create data (long-array [(count rows) cols]))))

(defn long-tensor
  "Numbers to a long tensor."
  [numbers]
  (AbstractTensor/create (long-array numbers)
                         (long-array [(count numbers)])))

(defn tensor->floats
  "Copy of a float tensor's numbers."
  ^floats [tensor]
  (let [values (float-array (.numel tensor))]
    (.get (.data_ptr_float tensor) values)
    values))

(defn tensor->rows
  "Float tensor to rows of numbers."
  [tensor]
  (map vec (partition (.size tensor 1) (tensor->floats tensor))))

(defn make-network
  "Network with one hidden layer."
  [inputs hidden outputs]
  (let [module (Module.)
        first-layer (.register_module module "hidden" (LinearImpl. inputs hidden))
        last-layer (.register_module module "output" (LinearImpl. hidden outputs))]
    {:module module
     :layers #(.forward last-layer (torch/relu (.forward first-layer %)))}))

(def channels
  "Filters in each convolution block."
  [16 32 64 128])

(defn conv-block
  "Convolution, normalization, ReLU, 2x2 max pooling."
  [x {:keys [conv norm]}]
  (torch/max_pool2d (torch/relu (.forward norm (.forward conv x))) (long-array [2 2])))

(defn make-cnn
  "Convolution blocks, averaged over three parts."
  [height width outputs]
  (let [module (Module.)
        add #(.register_module module %1 %2)
        blocks (mapv (fn [[in out]]
                       {:conv (add (str "conv" out)
                                   (Conv2dImpl. in out (LongPointer. (long-array [3 3]))))
                        :norm (add (str "norm" out)
                                   (BatchNorm2dImpl. (BatchNormOptions. (long out))))})
                     (partition 2 1 (cons 1 channels)))
        dropout (add "dropout" (DropoutImpl. 0.3))
        output (add "output" (LinearImpl. (* 3 (peek channels)) outputs))]
    {:module     module
     :batch-size 32
     :layers     (fn [x]
                   (let [images (.reshape x (long-array [-1 1 height width]))
                         maps (reduce conv-block images blocks)
                         parts (torch/adaptive_avg_pool2d maps (long-array [3 1]))]
                     (.forward output (.forward dropout (.flatten parts 1 -1)))))}))

(defn forward
  "Log-probabilities of each emotion."
  [network x]
  (torch/log_softmax ((:layers network) x) 1))

(defn batches
  "Shuffled row numbers, nil for all rows."
  [n size]
  (if size
    (let [order (torch/randperm (long n))]
      (mapv #(.narrow order 0 % (min size (- n %))) (range 0 n size)))
    [nil]))

(defn training-loss
  "Cross-entropy with softened labels."
  [network x y]
  (let [options (CrossEntropyLossOptions.)]
    (.put (.label_smoothing options) (double (:smoothing network 0.0)))
    (torch/cross_entropy ((:layers network) x) y options)))

(defn make-optimizer
  "Adam with optional weight decay."
  [network learning-rate]
  (let [options (AdamWOptions. (double learning-rate))]
    (.put (.weight_decay options) (double (:weight-decay network 0.0)))
    (AdamW. (.parameters (:module network)) options)))

(defn step!
  "One Adam step, returns its loss."
  [network optimizer x y batch]
  (.train (:module network) true)
  (with-open [_ (PointerScope.)]
    (let [rows #(if batch (.index_select % 0 batch) %)
          loss (training-loss network (rows x) (rows y))]
      (.zero_grad optimizer)
      (.backward loss)
      (.step optimizer)
      (.item_float loss))))

(defn train!
  "Trains with Adam, reports each epoch."
  ([network x y epochs learning-rate]
   (train! network x y epochs learning-rate identity))
  ([network x y epochs learning-rate report]
   (let [optimizer (make-optimizer network learning-rate)]
     (mapv (fn [_]
             (let [losses (mapv #(step! network optimizer x y %)
                                (batches (.size x 0) (:batch-size network)))]
               (report (/ (reduce + losses) (count losses)))))
           (range epochs)))))

(defn chunks
  "Rows in pieces of 120, saves memory."
  [x]
  (let [n (.size x 0)]
    (map #(.narrow x 0 % (min 120 (- n %))) (range 0 n 120))))

(defn loss
  "Mean loss on rows with labels."
  [network x y]
  (.eval (:module network))
  (/ (reduce + (map (fn [xs ys]
                      (with-open [_ (NoGradGuard.)
                                  _ (PointerScope.)]
                        (* (.size xs 0) (.item_float (torch/nll_loss (forward network xs) ys)))))
                    (chunks x) (chunks y)))
     (.size x 0)))

(defn probabilities
  "Emotion probabilities for each row."
  [network x]
  (.eval (:module network))
  (apply concat (mapv (fn [xs]
                        (with-open [_ (NoGradGuard.)
                                    _ (PointerScope.)]
                          (tensor->rows (.exp (forward network xs)))))
                      (chunks x))))

(defn weights
  "Named weights and running averages."
  [network]
  (into {} (for [dict [(.named_parameters (:module network)) (.named_buffers (:module network))]
                 i (range (.size dict))
                 :let [item (.get dict i)
                       weight-name (.getString (.key item))
                       tensor (.value item)]
                 :when (not (str/ends-with? weight-name "num_batches_tracked"))]
             [weight-name {:shape  (mapv #(.size tensor %) (range (.dim tensor)))
                           :values (tensor->floats tensor)}])))