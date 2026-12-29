(ns speech-emotion.onnx
  "Our networks as ONNX files, run by Diamond."
  (:require [clojure.java.io :as io]
            [uncomplicate.clojure-cpp :refer [pointer-pointer]]
            [uncomplicate.commons.core :refer [info release with-release]]
            [uncomplicate.diamond.internal.onnxrt.core :as onnx])
  (:import (java.io ByteArrayOutputStream)
           (java.nio ByteBuffer ByteOrder)
           (java.nio.file Files)
           (org.bytedeco.javacpp BytePointer FloatPointer Pointer)))

;; protobuf

(defn varint
  "Whole number, 7 bits in each byte."
  [n]
  (if (< n 128)
    [n]
    (cons (bit-or 128 (bit-and n 127)) (varint (bit-shift-right n 7)))))

(defn message
  "Bytes of numbered fields: numbers, texts, bytes."
  ^bytes [& fields]
  (let [out (ByteArrayOutputStream.)
        write! #(run! (fn [b] (.write out (int b))) (varint %))]
    (doseq [[number value] fields]
      (if (integer? value)
        (do (write! (* 8 number))
            (write! value))
        (let [^bytes content (if (string? value) (.getBytes ^String value "UTF-8") value)]
          (write! (+ 2 (* 8 number)))
          (write! (alength content))
          (.write out content))))
    (.toByteArray out)))

(defn float-bytes
  "Floats as little-endian bytes."
  ^bytes [^floats values]
  (let [buffer (.order (ByteBuffer/allocate (* 4 (alength values))) ByteOrder/LITTLE_ENDIAN)]
    (.put (.asFloatBuffer buffer) values)
    (.array buffer)))

;; model

(defn attribute
  "Named number or numbers of an operation."
  [[attribute-name value]]
  (if (vector? value)
    (apply message [1 attribute-name] [20 7] (map #(vector 8 %) value))
    (message [1 attribute-name] [20 2] [3 value])))

(defn node
  "One operation with inputs and output."
  [operation inputs output attributes]
  (apply message (concat (map #(vector 1 %) inputs)
                         [[2 output] [4 operation]]
                         (map #(vector 5 (attribute %)) attributes))))

(defn weight-tensor
  "Named weights."
  [[weight-name {:keys [shape values]}]]
  (apply message (concat (map #(vector 1 %) shape)
                         [[2 1] [8 weight-name] [9 (float-bytes values)]])))

(defn port
  "Input or output of the model."
  [port-name shape]
  (let [sizes (apply message (map #(vector 1 (message [1 %])) shape))]
    (message [1 port-name] [2 (message [1 (message [1 1] [2 sizes])])])))

(defn nodes
  "Operations, each fed by the previous one."
  [steps]
  (let [outputs (conj (mapv #(str "step" %) (range 1 (count steps))) "probabilities")]
    (map (fn [[operation weights attributes] input output]
           (node operation (cons input weights) output attributes))
         steps (cons "sound" outputs) outputs)))

(defn model
  "ONNX file of a network, for one input."
  ^bytes [input-shape steps weights output-count]
  (message [1 8]
           [8 (message [2 17])]
           [7 (apply message (concat (map #(vector 1 %) (nodes steps))
                                     [[2 "emotions"]]
                                     (map #(vector 5 (weight-tensor %)) weights)
                                     [[11 (port "sound" input-shape)]
                                      [12 (port "probabilities" [1 output-count])]]))]))

(defn dense
  "Operation of a fully connected layer."
  [layer]
  ["Gemm" [(str layer ".weight") (str layer ".bias")] {"transB" 1}])

(def mlp-steps
  "Operations of the network with one hidden layer."
  [(dense "hidden") ["Relu"] (dense "output") ["Softmax" [] {"axis" 1}]])

(defn block-steps
  "Operations of one convolution block."
  [channels]
  (let [weights (fn [layer parts] (map #(str layer channels "." %) parts))]
    [["Conv" (weights "conv" ["weight" "bias"]) {"kernel_shape" [3 3]}]
     ["BatchNormalization" (weights "norm" ["weight" "bias" "running_mean" "running_var"])]
     ["Relu"]
     ["MaxPool" [] {"kernel_shape" [2 2] "strides" [2 2]}]]))

(defn cnn-steps
  "Operations of the CNN, for 150x64 images."
  [channels]
  (concat (mapcat block-steps channels)
          [["AveragePool" [] {"kernel_shape" [3 2] "strides" [2 2]}]
           ["Flatten" [] {"axis" 1}]
           (dense "output")
           ["Softmax" [] {"axis" 1}]]))

;; running

(defn model-bytes
  "Contents of a network file."
  ^BytePointer [path]
  (BytePointer. (Files/readAllBytes (.toPath (io/file path)))))

(defn zero-tensors
  "Zero-filled tensors for described inputs or outputs."
  [descriptions]
  (update-vals descriptions
               (fn [{:keys [shape data-type]}]
                 (let [tensor (onnx/onnx-tensor (mapv #(max 1 %) shape) data-type)
                       ^Pointer data (onnx/mutable-data tensor)]
                   (Pointer/memset data 0 (.capacity data))
                   tensor))))

(defn float-memory
  "Memory of a float tensor."
  ^FloatPointer [tensor]
  (FloatPointer. ^Pointer (onnx/mutable-data tensor)))

(defn run-session!
  "Runs a session on tensors given by name."
  [session runner inputs outputs]
  (runner (pointer-pointer (mapv inputs (onnx/input-name session)))
          (pointer-pointer (mapv outputs (onnx/output-name session)))))

(defn probabilities
  "Our saved network's output for each row."
  [path rows]
  (with-release [env (onnx/environment)
                 options (onnx/options)
                 content (model-bytes path)
                 session (onnx/session env content options)
                 runner (onnx/runner* session)]
                (let [inputs (zero-tensors (info session :input))
                      outputs (zero-tensors (info session :output))
                      result (float-array (apply * (get-in (info session :output) ["probabilities" :shape])))
                      guess (fn [row]
                              (.put (float-memory (inputs "sound")) (float-array row))
                              (run-session! session runner inputs outputs)
                              (.get (float-memory (outputs "probabilities")) result)
                              (vec result))
                      guesses (mapv guess rows)]
                  (run! release (concat (vals inputs) (vals outputs)))
                  guesses)))