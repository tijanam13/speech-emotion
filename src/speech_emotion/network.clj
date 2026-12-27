(ns speech-emotion.network
  "Neural networks with LibTorch."
  (:import (org.bytedeco.javacpp LongPointer PointerScope)
           (org.bytedeco.pytorch AbstractTensor Module LinearImpl Conv2dImpl
                                 Adam AdamOptions LongOptional NoGradGuard)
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

(defn tensor->vec
  "Long tensor to a vector."
  [tensor]
  (let [values (long-array (.numel tensor))]
    (.get (.data_ptr_long tensor) values)
    (vec values)))

(defn make-network
  "Network with one hidden layer."
  [inputs hidden outputs]
  (let [module (Module.)
        first-layer (.register_module module "hidden" (LinearImpl. inputs hidden))
        last-layer (.register_module module "output" (LinearImpl. hidden outputs))]
    {:module module
     :layers #(.forward last-layer (torch/relu (.forward first-layer %)))}))

(defn conv-block
  "Convolution, ReLU, 2x2 max pooling."
  [conv x]
  (torch/max_pool2d (torch/relu (.forward conv x)) (long-array [2 2])))

(defn make-cnn
  "Two convolutions, averaged over three parts."
  [height width outputs]
  (let [module (Module.)
        kernel (LongPointer. (long-array [3 3]))
        conv1 (.register_module module "conv1" (Conv2dImpl. 1 16 kernel))
        conv2 (.register_module module "conv2" (Conv2dImpl. 16 32 kernel))
        output (.register_module module "output" (LinearImpl. (* 32 3) outputs))]
    {:module     module
     :batch-size 32
     :layers     (fn [x]
                   (let [image (.reshape x (long-array [-1 1 height width]))
                         maps (conv-block conv2 (conv-block conv1 image))
                         parts (torch/adaptive_avg_pool2d maps (long-array [3 1]))]
                     (.forward output (.flatten parts 1 -1))))}))

(defn random-below
  "Random whole number from LibTorch."
  [n]
  (.item_long (torch/randint (long n) (long-array [1]))))

(defn augment
  "Shifts images, hides some time and frequencies."
  [height width x]
  (let [shift (* width (- (random-below 61) 30))
        images (.reshape (.roll x (long-array [shift]) (long-array [1]))
                         (long-array [-1 height width]))]
    (.zero_ (.narrow images 1 (random-below (- height 30)) 30))
    (.zero_ (.narrow images 2 (random-below (- width 4)) 4))
    images))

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

(defn step!
  "One Adam step, returns its loss."
  [network optimizer x y batch]
  (with-open [_ (PointerScope.)]
    (let [rows #(if batch (.index_select % 0 batch) %)
          change (or (:augment network) identity)
          loss (torch/nll_loss (forward network (change (rows x))) (rows y))]
      (.zero_grad optimizer)
      (.backward loss)
      (.step optimizer)
      (.item_float loss))))

(defn train!
  "Trains with Adam, reports each epoch."
  ([network x y epochs learning-rate]
   (train! network x y epochs learning-rate identity))
  ([network x y epochs learning-rate report]
   (let [optimizer (Adam. (.parameters (:module network))
                          (AdamOptions. learning-rate))]
     (mapv (fn [_]
             (let [losses (mapv #(step! network optimizer x y %)
                                (batches (.size x 0) (:batch-size network)))]
               (report (/ (reduce + losses) (count losses)))))
           (range epochs)))))

(defn loss
  "Mean loss on rows with labels."
  [network x y]
  (with-open [_ (NoGradGuard.)
              _ (PointerScope.)]
    (.item_float (torch/nll_loss (forward network x) y))))

(defn predict
  "Most probable emotion for each row."
  [network x]
  (with-open [_ (NoGradGuard.)
              _ (PointerScope.)]
    (tensor->vec (.argmax (forward network x) (LongOptional. 1) false))))