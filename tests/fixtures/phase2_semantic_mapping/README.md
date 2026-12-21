# The semantic-mapping regression, as it actually happened

`suite.json` and `flow.json` are version 2 of the approved QA suite and
version 1 of the approved flow of project
`fc4cc456-753a-4c59-8f62-3fc018b6f044` ("DemoBlaze - walkthrough"),
exported read-only from the database. The capture's 24 segments are the
ones in `../walkthrough_omitted_controls/segments.json`; this is the same
project, one stage further on - the flow reconstruction that kept failing
succeeded on 2026-10-12 at 07:16 and these are what it produced.

Two cases converted into runner steps that did not mean what they said:

* **QA-006** `Click the 'Add to cart' link`, target `add-to-cart-link`,
  exported as a click on `role=link[name="Cart"]` - the navigation link,
  not the control the case named. `match_key` did not fold the hyphens of
  an identifier, so the declared target matched no control; the resolver
  then fell back to reading the step's prose, where `cart` appears inside
  `add-to-cart-link`, and a shorter name won for being found first.
* **QA-014** `Check top navigation links in cart`, an inspection, exported
  as a click on the same Cart link. `check` was mapped to one operation for
  all cases, and the one it was mapped to changes application state.

Both are structurally valid runner steps. Neither is the test that was
written, which is why serialising cleanly is not evidence of a conversion.
