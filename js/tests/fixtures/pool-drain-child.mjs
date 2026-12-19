// Run one task on the shared pool, let the event loop drain, then submit
// another from a `beforeExit` listener registered after the pool's own.
const { workerPool } = await import(process.argv[2]);
await workerPool.runTask({ operation: 'noop', documentPath: '', params: {} }, 30000);
let again = false;
process.on('beforeExit', async () => {
  if (again) return;
  again = true;
  try {
    await workerPool.runTask({ operation: 'noop', documentPath: '', params: {} }, 30000);
    console.log('second task ran');
  } catch (e) {
    console.log(`second task failed: ${e.message}`);
  }
});
