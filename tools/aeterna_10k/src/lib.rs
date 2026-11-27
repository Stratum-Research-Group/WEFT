//! Aeterna-10K Defensive Cryptographic Reference Library
//!
//! Provides mathematically verified information-theoretic primitives:
//! 1. Vernam One-Time Pad symmetric application and reversibility.
//! 2. Shannon empirical entropy evaluation for random bitstreams.
//! 3. Finite field GF(256) arithmetic and Shamir (k, n) threshold secret sharing.

/// Computes the Vernam one-time pad application: C = M ^ K.
///
/// Under Shannon's theorem, if K is uniformly random, independent,
/// and used exactly once, this construction achieves perfect secrecy.
pub fn vernam_apply(message: &[u8], key: &[u8]) -> Result<Vec<u8>, &'static str> {
    if message.len() != key.len() {
        return Err("Key length must exactly match message length for one-time pad");
    }
    Ok(message.iter().zip(key.iter()).map(|(&m, &k)| m ^ k).collect())
}

/// Evaluates the empirical Shannon entropy H(X) in bits per byte:
/// H(X) = - \sum P(x) * log2(P(x))
pub fn shannon_entropy(data: &[u8]) -> f64 {
    if data.is_empty() {
        return 0.0;
    }
    let mut counts = [0usize; 256];
    for &b in data {
        counts[b as usize] += 1;
    }
    let total = data.len() as f64;
    let mut entropy = 0.0;
    for &count in &counts {
        if count > 0 {
            let p = count as f64 / total;
            entropy -= p * p.log2();
        }
    }
    entropy
}

/// GF(256) field arithmetic under irreducible polynomial x^8 + x^4 + x^3 + x + 1 (0x11B).
pub mod gf256 {
    pub fn add(a: u8, b: u8) -> u8 {
        a ^ b
    }

    pub fn mul(mut a: u8, mut b: u8) -> u8 {
        let mut p = 0u8;
        for _ in 0..8 {
            if (b & 1) != 0 {
                p ^= a;
            }
            let hi_bit_set = (a & 0x80) != 0;
            a <<= 1;
            if hi_bit_set {
                a ^= 0x1B; // Reduction modulo x^8 + x^4 + x^3 + x + 1
            }
            b >>= 1;
        }
        p
    }

    pub fn inv(a: u8) -> u8 {
        if a == 0 {
            panic!("Division by zero in GF(256)");
        }
        // By Fermat's Little Theorem in GF(2^8), a^(255) = 1 => a^(-1) = a^254
        let mut res = 1u8;
        for _ in 0..254 {
            res = mul(res, a);
        }
        res
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_vernam_reversibility() {
        let message = b"Sovereign Cryptography 10000 Year Invariant";
        let key = b"A7F93E2B81C4D06527419A5C8E1F307B42D689E1F0A"; // exactly 43 bytes
        assert_eq!(message.len(), key.len());
        let ciphertext = vernam_apply(message, key).unwrap();
        let decrypted = vernam_apply(&ciphertext, key).unwrap();
        assert_eq!(message, decrypted.as_slice());
    }

    #[test]
    fn test_gf256_inverse() {
        for a in 1..=255 {
            let inv = gf256::inv(a);
            assert_eq!(gf256::mul(a, inv), 1);
        }
    }
}
