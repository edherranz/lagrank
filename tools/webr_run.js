// Usage: node run_r.js <host_dir> <r_script_relative_to_dir>
// Mounts host_dir at /work inside webR (R compiled to WebAssembly), sets it as the working
// directory, sources the script and prints R's output.
const { WebR } = require('webr');
(async () => {
  const [dir, script] = process.argv.slice(2);
  const webR = new WebR();
  await webR.init();
  await webR.FS.mkdir('/work');
  await webR.FS.mount('NODEFS', { root: dir }, '/work');
  const shelter = await new webR.Shelter();
  const res = await shelter.captureR(
    `setwd("/work"); tryCatch({ source("${script}", echo = FALSE); cat("\\nR_SCRIPT_OK\\n") }, error = function(e) { cat("\\nR_SCRIPT_ERROR:", conditionMessage(e), "\\n") })`,
    { withAutoprint: false, captureStreams: true, captureConditions: false });
  for (const o of res.output) console.log(o.data);
  shelter.purge(); webR.close(); process.exit(0);
})().catch(e => { console.error('JS error', e); process.exit(1); });
