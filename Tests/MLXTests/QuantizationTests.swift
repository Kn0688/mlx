// Copyright © 2025 Apple Inc.

import Foundation
import MLX
import MLXNN
import XCTest

class QuantizationTests: XCTestCase {
    func testQuantizedLinearShapeDesc() {
        let linear1 = Linear(512, 1024)
        let quantized1 = linear1.toQuantized(groupSize: 64, bits: 4)
        XCTAssertEqual(
            quantized1.describeExtra(0), "(inputDimensions=512, outputDimensions=1024, bias=true)")
        let linear2 = Linear(1024, 512, bias: false)
        let quantized2 = linear2.toQuantized(groupSize: 128, bits: 8)
        XCTAssertEqual(
            quantized2.describeExtra(0), "(inputDimensions=1024, outputDimensions=512, bias=false)")
        let linear3 = Linear(512, 1024)
        let quantized3 = linear3.toQuantized(groupSize: 32, bits: 4, mode: .mxfp4)
        XCTAssertEqual(
            quantized3.describeExtra(0), "(inputDimensions=512, outputDimensions=1024, bias=true)")
    }

    func testQuantizedEmbeddingShapeDesc() {
        let embedding1 = Embedding(embeddingCount: 512, dimensions: 1024)
        let quantized1 = embedding1.toQuantized(groupSize: 64, bits: 4)
        XCTAssertEqual(quantized1.describeExtra(0), "(embeddingCount=512, dimensions=1024)")
        let embedding2 = Embedding(embeddingCount: 1024, dimensions: 512)
        let quantized2 = embedding2.toQuantized(groupSize: 128, bits: 8)
        XCTAssertEqual(
            quantized2.describeExtra(0), "(embeddingCount=1024, dimensions=512)")
        let embedding3 = Embedding(embeddingCount: 512, dimensions: 1024)
        let quantized3 = embedding3.toQuantized(groupSize: 32, bits: 4, mode: .mxfp4)
        XCTAssertEqual(
            quantized3.describeExtra(0), "(embeddingCount=512, dimensions=1024)")
    }

    func testQuantizedLinearMxfp4DoesNotCreateAffineBiases() {
        let quantized = QuantizedLinear(64, 64, groupSize: 32, bits: 4, mode: .mxfp4)
        XCTAssertNil(quantized.biases)
    }

    func testQuantizedMMParakeetFFShapesMatchDenseReference() {
        let dtypes: [DType] = [.float16, .bfloat16]
        for (m, k, n, seed) in [(188, 1024, 4096, 42), (188, 4096, 1024, 52)] {
            for dtype in dtypes {
                let x = MLXRandom.normal(
                    [1, m, k], key: MLXRandom.key(UInt64(seed))).asType(dtype)
                let weight = MLXRandom.normal(
                    [n, k], key: MLXRandom.key(UInt64(seed + 1))).asType(dtype)
                let q = quantized(weight, groupSize: 64, bits: 8)
                let denseWeight = dequantized(
                    q.wq, scales: q.scales, biases: q.biases,
                    groupSize: 64, bits: 8, dtype: dtype)
                let expected = matmul(x, denseWeight.swappedAxes(-2, -1))
                let actual = quantizedMM(
                    x, q.wq, scales: q.scales, biases: q.biases,
                    transpose: true, groupSize: 64, bits: 8)
                XCTAssertTrue(
                    allClose(actual, expected, rtol: 0.01, atol: 0.02).all().item(),
                    "QMM differs from dense reference for M=\(m), K=\(k), N=\(n), dtype=\(dtype)")
            }
        }
    }
}
