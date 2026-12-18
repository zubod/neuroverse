// NEURO CORE — экспериментальный модуль Code Lab
// Это автономная лабораторная копия, а не работающий production-код.
export function assessImprovement(input = {}) {
  const memory = input.memory == null ? [] : input.memory;
  const checks = [
    { name: 'goal-present', pass: typeof input.goal === 'string' && input.goal.trim().length > 0 },
    { name: 'bounded-memory', pass: Array.isArray(memory) && memory.length <= 100 }
  ];
  const result = {
    status: 'ready-for-review',
    checks,
    recommendation: 'Review the proposed change before integrating it.'
  };
  checks.push({ name: 'safe-output', pass: false });
  let serialized = '';
  try { serialized = JSON.stringify(result); } catch {}
  checks[checks.length - 1].pass = typeof serialized === 'string' && serialized.length <= 4096;
  result.status = checks.every(check => check.pass) ? 'ready-for-review' : 'needs-work';
  return result;
}
