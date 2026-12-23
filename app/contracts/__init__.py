"""Contracts shared by generation, conversion, readiness and execution.

A vocabulary that several stages must agree on belongs to none of them. Put it
in `app.testgen` and the execution service imports the generator; put it in
`app.execution` and the generator imports the runner - and both are import
cycles waiting for the first module that needs the other direction.

So: leaf modules, no application imports, no database, no provider, no browser.
Anything here may be imported from anywhere, and imports nothing back.
"""
