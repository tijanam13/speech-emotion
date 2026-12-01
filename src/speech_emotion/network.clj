(ns speech-emotion.network
  "Neural network with LibTorch."
  (:import (org.bytedeco.pytorch AbstractTensor Module LinearImpl
                                 Adam AdamOptions LongOptional)
           (org.bytedeco.pytorch.global torch)))

(defn set-seed!
  "Fixed random seed, so training gives the same result."
  [seed]
  (torch/manual_seed (long seed)))

(defn float-tensor
  "Rows to a float tensor."
  [rows]
  (AbstractTensor/create (float-array (flatten rows))
                         (long-array [(count rows) (count (first rows))])))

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
  (let [module (Module.)]
    {:module module
     :hidden (.register_module module "hidden" (LinearImpl. inputs hidden))
     :output (.register_module module "output" (LinearImpl. hidden outputs))}))

(defn forward
  "Log-probabilities of each emotion."
  [network x]
  (torch/log_softmax (.forward (:output network)
                               (torch/relu (.forward (:hidden network) x)))
                     1))

(defn train!
  "Trains with Adam, returns losses."
  [network rows labels epochs learning-rate]
  (let [optimizer (Adam. (.parameters (:module network))
                         (AdamOptions. learning-rate))
        x (float-tensor rows)
        y (long-tensor labels)]
    (mapv (fn [_]
            (.zero_grad optimizer)
            (let [loss (torch/nll_loss (forward network x) y)]
              (.backward loss)
              (.step optimizer)
              (.item_float loss)))
          (range epochs))))

(defn predict
  "Most probable emotion for each row."
  [network rows]
  (tensor->vec (.argmax (forward network (float-tensor rows))
                        (LongOptional. 1)
                        false)))