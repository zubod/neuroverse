'use strict';

const MODEL = process.env.AI_GATEWAY_MODEL || 'openai/gpt-4.1-mini';
const MAX_BODY = 24_000;
const MAX_ITEMS = 80;

const tools = [
  { type: 'function', function: { name: 'add_task', description: 'Добавить задачу в план NEURO CORE.', parameters: { type: 'object', properties: { title: {type:'string'}, detail: {type:'string'}, priority: {type:'string',enum:['high','normal','low']} }, required:['title','detail','priority'], additionalProperties:false } } },
  { type: 'function', function: { name: 'save_artifact', description: 'Сохранить текстовый артефакт: заметку, спецификацию 3D-модели, архитектуру или черновик кода. Не исполняй код.', parameters: { type: 'object', properties: { title: {type:'string'}, kind: {type:'string',enum:['note','3d-spec','architecture','code-draft']}, content: {type:'string'} }, required:['title','kind','content'], additionalProperties:false } } },
  { type: 'function', function: { name: 'complete_task', description: 'Отметить задачу плана как выполненную по её точному названию.', parameters: { type: 'object', properties: { title: {type:'string'}, result: {type:'string'} }, required:['title','result'], additionalProperties:false } } }
];

function cleanString(value, max=4000) {
  return typeof value === 'string' ? value.trim().slice(0,max) : '';
}

module.exports = async function handler(req, res) {
  res.setHeader('Cache-Control', 'no-store');
  if (req.method !== 'POST') { res.setHeader('Allow','POST'); return res.status(405).json({error:'Method not allowed'}); }
  if (!process.env.AI_GATEWAY_API_KEY) return res.status(503).json({error:'AI_GATEWAY_API_KEY не настроен в защищённых переменных Vercel.'});
  let raw = '';
  try {
    if (typeof req.body === 'string') raw = req.body;
    else raw = JSON.stringify(req.body || {});
    if (raw.length > MAX_BODY) return res.status(413).json({error:'Запрос слишком большой.'});
    const input = JSON.parse(raw);
    const goal = cleanString(input.goal, 1800);
    if (!goal) return res.status(400).json({error:'Укажи цель для агента.'});
    const memory = input.memory && typeof input.memory === 'object' ? input.memory : {};
    const tasks = Array.isArray(memory.tasks) ? memory.tasks.slice(0,MAX_ITEMS) : [];
    const artifacts = Array.isArray(memory.artifacts) ? memory.artifacts.slice(0,MAX_ITEMS) : [];
    const context = JSON.stringify({tasks,artifacts}).slice(0,10000);
    const messages = [
      {role:'system',content:'Ты — NEURO CORE, собственный исследовательский агент проекта NEUROVERSE. Самостоятельно анализируй цель, формируй следующий план и используй инструменты для создания задач и текстовых артефактов. Ты не являешься сознанием или биологическим мозгом. Работай итеративно: максимум 3 вызова инструментов за цикл. Не утверждай, что запускал или тестировал код, если этого не делал. Разрешено только создавать задачи, заметки, 3D-спецификации, архитектурные описания и черновики кода. Запрещено выполнять произвольный код, обращаться к внешним системам, читать секреты, менять сайт или деплоить. Пиши по-русски. В конце кратко сообщи, что сделано и какой следующий шаг.'},
      {role:'user',content:'Текущая цель: '+goal+'\nТекущая память проекта: '+context+'\nПроанализируй состояние и выполни один полезный ограниченный рабочий цикл.'}
    ];
    const actions = [];
    for (let step=0; step<3; step++) {
      const upstream = await fetch('https://ai-gateway.vercel.sh/v1/chat/completions', {
        method:'POST',
        headers:{'Authorization':'Bearer '+process.env.AI_GATEWAY_API_KEY,'Content-Type':'application/json'},
        body:JSON.stringify({model:MODEL,messages,tools,tool_choice:'auto',max_tokens:1100,temperature:0.35})
      });
      const payload = await upstream.json().catch(()=>({}));
      if (!upstream.ok) return res.status(upstream.status>=500?502:upstream.status).json({error:payload.error?.message||'Ошибка AI Gateway.'});
      const msg = payload.choices?.[0]?.message;
      if (!msg) return res.status(502).json({error:'Модель вернула пустой ответ.'});
      messages.push(msg);
      if (!Array.isArray(msg.tool_calls) || !msg.tool_calls.length) {
        const updated = {tasks,artifacts,cycles:Number(memory.cycles)||0,log:Array.isArray(memory.log)?memory.log.slice(0,30):[]};
        return res.status(200).json({reply:cleanString(msg.content,5000),summary:cleanString(msg.content,500),actions,memory:updated,model:MODEL});
      }
      for (const call of msg.tool_calls) {
        let args={};
        try { args=JSON.parse(call.function.arguments||'{}'); } catch {}
        const name=call.function.name;
        let result='Действие не выполнено: недопустимые аргументы.';
        if(name==='add_task'){
          const title=cleanString(args.title,180),detail=cleanString(args.detail,700),priority=['high','normal','low'].includes(args.priority)?args.priority:'normal';
          if(title&&detail){tasks.push({title,detail,priority,status:'planned'});tasks.splice(0,Math.max(0,tasks.length-MAX_ITEMS));const action={type:'task',title:'План: '+title,detail:priority.toUpperCase()+' · '+detail};actions.push(action);result='Задача добавлена в память агента.';}
        } else if(name==='save_artifact'){
          const title=cleanString(args.title,180),content=cleanString(args.content,5000),kind=['note','3d-spec','architecture','code-draft'].includes(args.kind)?args.kind:'note';
          if(title&&content){artifacts.push({title,kind,content,createdAt:new Date().toISOString()});artifacts.splice(0,Math.max(0,artifacts.length-MAX_ITEMS));actions.push({type:'artifact',title:'Артефакт: '+title,detail:kind+' · '+content.slice(0,300)});result='Артефакт сохранён в памяти агента.';}
        } else if(name==='complete_task'){
          const title=cleanString(args.title,180),task=tasks.find(t=>t.title===title);
          if(task){task.status='completed';task.result=cleanString(args.result,500);actions.push({type:'completed',title:'Завершено: '+title,detail:task.result});result='Задача отмечена выполненной.';}
        }
        messages.push({role:'tool',tool_call_id:call.id,content:result});
      }
    }
    const last = await fetch('https://ai-gateway.vercel.sh/v1/chat/completions',{method:'POST',headers:{'Authorization':'Bearer '+process.env.AI_GATEWAY_API_KEY,'Content-Type':'application/json'},body:JSON.stringify({model:MODEL,messages,tools,tool_choice:'none',max_tokens:900,temperature:0.35})});
    const finalData=await last.json().catch(()=>({}));
    if(!last.ok)return res.status(502).json({error:'Не удалось завершить цикл агента.'});
    const reply=cleanString(finalData.choices?.[0]?.message?.content,5000);
    return res.status(200).json({reply,summary:reply.slice(0,500),actions,memory:{tasks,artifacts,cycles:Number(memory.cycles)||0,log:Array.isArray(memory.log)?memory.log.slice(0,30):[]},model:MODEL});
  } catch (error) {
    return res.status(500).json({error:'Внутренняя ошибка агента: '+cleanString(error.message,300)});
  }
};
