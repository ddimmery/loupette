// The scoring version: how Loupette turns a text and a manifest into scores.
// Reports record it, so /verify can score a text the way the report did.
//
// Add a version when a change here gives different scores for the same model,
// settings and text. Keep the old behavior, marked @deprecated, for /verify only.
//
//   1  Texts over the token limit lost the tokenizer's closing tokens ([SEP],
//      </s>), which could give them very wrong scores. Reports from before
//      versions were recorded are version 1.
//   2  Closing tokens are kept, as in Python transformers.
//
// If old versions become a burden: publish the last build that has them as its
// own Cloudflare Pages project (a project's current production deployment is
// never deleted, unlike older deployments), have /verify send those reports
// there, and delete the deprecated code.

/** The version used for everything but reproducing older reports. */
export const SCORING = 2;

/** @deprecated Cuts off closing tokens. Only for reproducing version 1 reports. */
export const SCORING_CUTS_CLOSING_TOKENS = 1;
