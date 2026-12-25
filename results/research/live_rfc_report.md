# Research Report

## Answers

- **JSON encoding:** UTF-8 [E1]

- **Robots.txt – unreachable vs. unavailable servers:** Unreachable (server/network errors, e.g. 5xx): crawler MUST assume complete disallow. Unavailable (4xx): crawler MAY access any resources on the server [E2, E3]

- **HTTP status 429:** 429 Too Many Requests; the response MAY carry a Retry-After header indicating how long to wait before making a new request [E4, E5]

- **Robots.txt – caching and equal rules:** A crawler SHOULD NOT use a cached robots.txt for more than 24 hours unless the file is unreachable; when allow and disallow rules are equivalent/equal, the allow rule SHOULD be used [E6, E7]

- **Well-known URI prefix:** RFC 8615 reserves the path prefix `/.well-known/`; the registry of names under it is maintained by IANA (Internet Assigned Numbers Authority) [E8, E9, E10]

## Open Questions and Contradictions

None reported by the research workers.

## Sources

- [E1] https://www.rfc-editor.org/rfc/rfc8259.txt - <https://www.rfc-editor.org/rfc/rfc8259.txt> (fetched 2026-12-25T07:33:48Z; quoted: "JSON text exchanged between systems that are not part of a closed ecosystem MUST be encoded using UTF-8 [RFC3629].")
- [E2] https://www.rfc-editor.org/rfc/rfc9309.txt - <https://www.rfc-editor.org/rfc/rfc9309.txt> (fetched 2026-12-25T07:33:44Z; quoted: "If the robots.txt file is unreachable due to server or network errors, this means the robots.txt file is undefined and the crawler MUST assume complete disallow.")
- [E3] https://www.rfc-editor.org/rfc/rfc9309.txt - <https://www.rfc-editor.org/rfc/rfc9309.txt> (fetched 2026-12-25T07:33:44Z; quoted: "If a server status code indicates that the robots.txt file is unavailable to the crawler, then the crawler MAY access any resources on the server.")
- [E4] https://www.rfc-editor.org/rfc/rfc6585.txt - <https://www.rfc-editor.org/rfc/rfc6585.txt> (fetched 2026-12-25T07:33:50Z; quoted: "The 429 status code indicates that the user has sent too many requests in a given amount of time ("rate limiting").")
- [E5] https://www.rfc-editor.org/rfc/rfc6585.txt - <https://www.rfc-editor.org/rfc/rfc6585.txt> (fetched 2026-12-25T07:33:50Z; quoted: "The response representations SHOULD include details explaining the condition, and MAY include a Retry-After header indicating how long to wait before making a new request.")
- [E6] https://www.rfc-editor.org/rfc/rfc9309.txt - <https://www.rfc-editor.org/rfc/rfc9309.txt> (fetched 2026-12-25T07:33:44Z; quoted: "Crawlers SHOULD NOT use the cached version for more than 24 hours, unless the robots.txt file is unreachable.")
- [E7] https://www.rfc-editor.org/rfc/rfc9309.txt - <https://www.rfc-editor.org/rfc/rfc9309.txt> (fetched 2026-12-25T07:33:44Z; quoted: "If an "allow" rule and a "disallow" rule are equivalent, then the "allow" rule SHOULD be used.")
- [E8] https://www.rfc-editor.org/rfc/rfc8615.txt - <https://www.rfc-editor.org/rfc/rfc8615.txt> (fetched 2026-12-25T07:33:46Z; quoted: "this memo reserves a path prefix in HTTP, HTTPS, WebSocket (WS), and Secure WebSocket (WSS) URIs for these "well-known locations", "/.well-known/".")
- [E9] https://www.rfc-editor.org/rfc/rfc8615.txt - <https://www.rfc-editor.org/rfc/rfc8615.txt> (fetched 2026-12-25T07:33:46Z; quoted: "The "Well-Known URIs" registry is located at < https://www.iana.org/assignments/well-known-uris/>.")
- [E10] https://www.rfc-editor.org/rfc/rfc8615.txt - <https://www.rfc-editor.org/rfc/rfc8615.txt> (fetched 2026-12-25T07:33:46Z; quoted: "IANA will direct the senders of any incoming registry requests to this document and, if defined, the processes established by the expert(s); typically, this will mean referring them to the registry We ...")

