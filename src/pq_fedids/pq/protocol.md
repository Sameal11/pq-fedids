# PQ channel (Person C)

## One round
1. Server creates a new ML-KEM key pair and signs (round, public key, model) with ML-DSA.
2. Client verifies the signature and rejects old rounds.
3. Client encapsulates, derives an AES-256 key with HKDF-SHA-256 (bound to round and client ID).
4. Client encrypts the update with AES-256-GCM (random 12-byte nonce).
5. Client signs (round, client ID, KEM ciphertext, nonce, encrypted update).
6. Server verifies the signature, checks round and replay, decapsulates and decrypts.

## Contract with Person B
| Call | Where | Purpose |
| --- | --- | --- |
| `server.new_round(round, model_bytes)` | server | signed offer to broadcast |
| `client.accept_offer(offer)` | client | verified model bytes |
| `client.seal(update_bytes, round, client_id)` | client | envelope |
| `server.open_envelope(envelope)` | server | update bytes, or `SecurityError` |
| `server.open_with_sender(envelope)` | server | `(client_id, update)` for weighted FedAvg |

Keys are given to `ClientPQ` and `ServerPQ` when they are created. If an update is
rejected, leave that client out of the round's average. Use one `ServerPQ` for the
whole run and one `ClientPQ` per client; they remember the current round.

## Limits
- The server sees each update after decryption. Secure aggregation or differential
  privacy is needed to change that.
- Signed updates and keys do not stop a malicious but registered client from poisoning.
- Round memory is in RAM. After a restart, a client would accept an old signed offer
  again; its reply cannot be decrypted by the server's new key.
- The registry file must be distributed to all parties through a trusted route.
- Client IDs and round numbers travel in clear text.
- Timing and size measurements come from one machine, not a network.
- liboqs is for prototyping and evaluation; check its guidance before production use.