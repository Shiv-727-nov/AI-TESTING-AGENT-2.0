/* ================================================================
   A resolver hook so `node --test` can load the application's own
   modules.

   The app is bundled by Next, whose resolver adds `.ts`/`.tsx` to an
   extensionless specifier. Node's ESM resolver does not, so
   `import { apiGet } from '../client'` fails under the test runner even
   though it is correct in the application.

   Rather than rewrite every import in `src/` to carry an extension —
   which would be a change to shipping code made purely for the tests —
   this hook does what the bundler does. It uses `module.registerHooks`,
   which is built into Node, so no dependency is added.

   Only the extension is ever added: a specifier that resolves on its own
   is left alone, and nothing is stubbed, faked or rewritten.
   ================================================================ */

import { registerHooks } from 'node:module';

const EXTENSIONS = ['.ts', '.tsx', '/index.ts', '/index.tsx'];

registerHooks({
  resolve(specifier, context, nextResolve) {
    try {
      return nextResolve(specifier, context);
    } catch (error) {
      // Only relative/absolute specifiers get the bundler treatment;
      // a bare package name that does not resolve is a real failure.
      if (!specifier.startsWith('.') && !specifier.startsWith('/')) throw error;
      for (const extension of EXTENSIONS) {
        try {
          return nextResolve(specifier + extension, context);
        } catch {
          // Try the next extension.
        }
      }
      throw error;
    }
  },
});
