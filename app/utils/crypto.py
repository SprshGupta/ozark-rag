import base64
import os
from cryptography.hazmat.primitives.asymmetric import rsa, padding
from cryptography.hazmat.primitives import hashes, serialization


def generate_rsa_key_pair() -> tuple[str, str]:
    """Generate a new RSA-2048 key pair. Returns (private_key_pem, public_key_pem)."""
    private_key = rsa.generate_private_key(
        public_exponent=65537,
        key_size=2048,
    )
    private_pem = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    ).decode()
    public_pem = private_key.public_key().public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    ).decode()
    return private_pem, public_pem


def _get_private_key():
    pem = os.environ.get("RSA_PRIVATE_KEY", "").strip()
    if not pem:
        raise RuntimeError(
            "RSA_PRIVATE_KEY env var is not set. "
            "Generate a key pair with generate_rsa_key_pair() and store both keys in .env."
        )
    # Support base64-encoded DER or PEM for easier single-line env var storage
    if not pem.startswith("-----"):
        der_bytes = base64.b64decode(pem)
        return serialization.load_der_private_key(der_bytes, password=None)
    return serialization.load_pem_private_key(pem.encode(), password=None)


def _get_public_key():
    pem = os.environ.get("RSA_PUBLIC_KEY", "").strip()
    if not pem:
        raise RuntimeError(
            "RSA_PUBLIC_KEY env var is not set. "
            "Generate a key pair with generate_rsa_key_pair() and store both keys in .env."
        )
    if not pem.startswith("-----"):
        der_bytes = base64.b64decode(pem)
        return serialization.load_der_public_key(der_bytes)
    return serialization.load_pem_public_key(pem.encode())


def encrypt(plaintext: str) -> str:
    """Encrypt a plaintext string using RSA-OAEP (SHA-256). Returns base64-encoded ciphertext."""
    public_key = _get_public_key()
    ciphertext = public_key.encrypt(
        plaintext.encode(),
        padding.OAEP(
            mgf=padding.MGF1(algorithm=hashes.SHA256()),
            algorithm=hashes.SHA256(),
            label=None,
        ),
    )
    return base64.b64encode(ciphertext).decode()


def decrypt(ciphertext_b64: str) -> str:
    """Decrypt a base64-encoded RSA-OAEP (SHA-256) ciphertext."""
    private_key = _get_private_key()
    ciphertext = base64.b64decode(ciphertext_b64)
    plaintext = private_key.decrypt(
        ciphertext,
        padding.OAEP(
            mgf=padding.MGF1(algorithm=hashes.SHA256()),
            algorithm=hashes.SHA256(),
            label=None,
        ),
    )
    return plaintext.decode()


if __name__ == "__main__":
    private_pem, public_pem = generate_rsa_key_pair()
    print("RSA Private Key (store as RSA_PRIVATE_KEY in .env):")
    print(private_pem)
    print("RSA Public Key (store as RSA_PUBLIC_KEY in .env):")
    print(public_pem)
