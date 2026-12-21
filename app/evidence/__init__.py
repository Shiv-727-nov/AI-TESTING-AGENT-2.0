"""Resolving a source reference back to the evidence that supports it.

A `segment_id` in a flow artifact identifies a row in `source_segments` and
nothing more. This package is what turns that identifier into something a
reviewer can read: the stored excerpt, where it came from, how the claim relates
to it, and which stage asserted it.

`spans` decides whether a candidate quotation earns a precise character span.
`resolver` reads the canonical segment rows and builds the response envelope.
Neither invents a coordinate, a page number or a quotation.
"""
