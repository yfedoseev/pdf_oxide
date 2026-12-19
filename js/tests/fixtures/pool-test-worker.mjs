// A worker for the pool tests: echoes, exits mid-task, or throws.
import { parentPort } from 'node:worker_threads';

parentPort.on('message', (task) => {
  switch (task.operation) {
    case 'echo':
      parentPort.postMessage({ success: true, data: task.params, duration: 0 });
      break;
    case 'sleep':
      setTimeout(
        () => parentPort.postMessage({ success: true, data: 'slept', duration: task.params.ms }),
        task.params.ms
      );
      break;
    case 'crash':
      process.exit(3);
      break;
    case 'throw':
      // Thrown outside the handler's own error path: an uncaught exception,
      // which the pool sees as the worker's 'error' event, then its exit.
      setImmediate(() => {
        throw new Error('worker blew up');
      });
      break;
    default:
      parentPort.postMessage({ success: false, error: `unknown ${task.operation}`, duration: 0 });
  }
});
