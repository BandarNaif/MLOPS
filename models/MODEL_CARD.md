# Model card: Ticket Router 1.0.0

**Handover from Applied Research to AI Delivery.** This is the "validated model" you are asked to operationalize.

## Purpose
Classifies a short customer support message (English) into one of five categories so the ticket can be routed to the right team.

| Category | Typical message |
|---|---|
| `account_access` | "I cannot log in", "reset link does not arrive" |
| `appointment` | "reschedule my appointment", "any slots tomorrow?" |
| `document_request` | "renew my license", "download my certificate" |
| `payment` | "charged twice", "refund has not arrived" |
| `technical_error` | "app crashes", "error 500" |

## Files
| File | Content |
|---|---|
| `ticket_router.onnx` | The model artifact (TF-IDF + logistic regression, exported to ONNX) |
| `labels.json` | The five category names |

## Interface
| | Name | Type | Shape |
|---|---|---|---|
| Input | `text` | string tensor | `[batch, 1]` |
| Output 1 | `label` | string tensor | `[batch]` |
| Output 2 | `probabilities` | float tensor | `[batch, 5]`, columns in the order of `labels.json` |

Confidence = the largest value in `probabilities` for that row.

## Required preprocessing (must match training exactly)
Apply to every message **before** the model:
1. Convert to lowercase.
2. Replace every character that is not a letter `a-z`, a digit `0-9` or whitespace with a space.
3. Collapse repeated whitespace into one space and strip the ends.

Example: `"  URGENT:   my ACCOUNT is locked!! "` becomes `"urgent my account is locked"`.

The model does **not** do this internally. If the service skips it, predictions are silently different.

## Validation results
| Metric | Value |
|---|---|
| Hold-out accuracy | 0.96 (260 messages) |
| Release gate | accuracy on `data/eval/eval_set.csv` must be at least **0.90** |

`data/samples/golden_samples.json` holds 10 inputs with the exact outputs recorded in the research notebook. Use them for a parity test.

## Limits
- English only. Messages up to about 1000 characters.
- Knows only the five categories. A message about anything else is still forced into one of them, usually with lower confidence.
- **Demo model**: trained on a small set of synthetic messages for learning MLOps. The accuracy figure is not meaningful for real customers.
