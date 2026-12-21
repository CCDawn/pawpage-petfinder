/**
 * Entry point for `node --test tests/`.
 *
 * Node 24 resolves a directory argument through index.js when it treats the
 * argument as a module path, so this file imports every test module. Running
 * `node --test` (automatic discovery) or `node --test tests/*.test.js` still
 * finds the individual files directly.
 */
import './model_engine.test.js';
import './features.test.js';
import './urlstate.test.js';
import './model_contract.test.js';
import './outlook.test.js';
import './site_links.test.js';
