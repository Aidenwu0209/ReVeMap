/* Session-bound, bounded queries. Rendering only uses backend-selected IDs. */
(() => {
  const panel = document.createElement('section');
  panel.id = 'sceneQuery'; panel.className = 'card query-card';
  panel.innerHTML = `<div class="card-heading"><strong>场景查询</strong><button id="queryClose" type="button" aria-label="关闭查询">×</button></div>
    <form id="sceneQuestionForm"><label for="sceneQuestion">用一句话查找物体</label>
    <input id="sceneQuestion" type="text" maxlength="512" placeholder="桌子附近有哪些椅子" autocomplete="off">
    <label for="sceneUp">已确认的地图向上方向</label><select id="sceneUp"><option value="">尚未确定</option><option value="0,0,1">+Z</option><option value="0,0,-1">−Z</option><option value="0,1,0">+Y</option><option value="0,-1,0">−Y</option></select>
    <div class="query-actions"><button id="sceneAsk" type="submit">查询</button><button id="sceneClear" type="button">清除高亮</button><button id="sceneExport" type="button">导出场景图</button></div></form>
    <p class="query-hint">支持查找、计数、附近、上方、下方、包围盒包含与“且”条件。例：有几把椅子；实例#1附近且显示器下方的物体。</p>
    <div id="sceneAnswer" role="status" aria-live="polite">查询范围为当前地图中的预测对象。</div><div id="sceneCandidates"></div><div id="sceneEvidence"></div>`;
  const style = document.createElement('style');
  style.textContent = `.query-card{grid-column:1/-1}.query-card label{display:block;font-size:12px;color:#aaa;margin:12px 0 5px}.query-card input,.query-card select{width:100%;box-sizing:border-box;min-height:42px;font:inherit;color:#eee;background:#29292e;border:1px solid #555;border-radius:8px;padding:9px}.query-actions{display:flex;flex-wrap:wrap;gap:8px;margin-top:12px}.query-card button,.query-toggle{cursor:pointer;min-height:38px;color:#eee;background:#35353c;border:1px solid #666;border-radius:8px;padding:7px 10px}.query-card button:disabled{opacity:.5}.query-hint{font-size:12px;line-height:1.6;color:#a1a1aa}#sceneAnswer{font-size:14px;line-height:1.7;margin:12px 0}#sceneEvidence{font-size:12px;line-height:1.7;overflow-wrap:anywhere}#sceneEvidence a{color:#90c4ff;margin-right:10px}#sceneEvidence img{max-width:100%;max-height:180px;display:block;border-radius:6px;margin-top:8px}#sceneCandidates button{margin:4px}#queryClose{display:none}.query-toggle{display:none}.embed .query-toggle{display:block;position:fixed;right:82px;top:22px;z-index:15;background:#363638df;backdrop-filter:blur(15px)}.embed #sceneQuery{display:none;position:fixed;right:14px;top:78px;bottom:24px;width:min(360px,calc(100vw - 28px));overflow:auto;box-sizing:border-box;z-index:16;background:#1c1c1ef5;padding:18px;border:1px solid #555;border-radius:14px;box-shadow:0 8px 28px #0008}.embed #sceneQuery.query-open{display:block}.embed #queryClose{display:block;float:right}.query-card[hidden],.query-toggle[hidden]{display:none!important}`;
  document.head.appendChild(style);
  if (EMBED) document.body.appendChild(panel);
  else document.querySelector('.side').insertBefore(panel, document.getElementById('objectsCard'));
  const toggle = document.createElement('button'); toggle.className = 'query-toggle'; toggle.textContent = '查询';
  toggle.onclick = () => panel.classList.toggle('query-open'); document.body.appendChild(toggle);
  const el = id => document.getElementById(id);
  el('queryClose').onclick = () => panel.classList.remove('query-open');
  const retry = document.createElement('button'); retry.type = 'button'; retry.className = 'button';
  retry.textContent = '使用已保存数据重新处理'; retry.hidden = true;
  document.querySelector('.progress-card').appendChild(retry);
  retry.onclick = async () => {
    if (!currentSessionId || retry.disabled) return;
    retry.disabled = true;
    try {
      const response = await fetch(source() + '/api/reprocess', {method:'POST',
        headers:{'Content-Type':'application/json','X-Scan-Token':token},
        body:JSON.stringify({vlm:el('vlm').value,schedule:el('schedule').value,refine:el('refine').checked})});
      const state = await response.json(); if (!response.ok) throw Error(state.error || '重新处理失败');
      resetSession(currentSessionId); render(state);
    } catch (error) { el('notice').textContent = error.message; el('notice').style.display = 'block'; }
    finally { retry.disabled = false; }
  };
  let identity = '', pending = null;
  function cancelQuery() {
    pending?.abort(); pending = null; el('sceneAsk').disabled = false;
  }
  function clear() { el('sceneCandidates').replaceChildren(); el('sceneEvidence').replaceChildren(); window.scanQueryHighlight?.(null); }
  function source() { return currentSessionId ? '/s/' + encodeURIComponent(currentSessionId) : ''; }
  function up() { return el('sceneUp').value ? el('sceneUp').value.split(',').map(Number) : null; }
  function apply(result, base) {
    clear();
    let answer = result.answer || result.reason || result.status;
    if (LANG === 'en') {
      if (result.status === 'matched') answer = result.count ? 'Matched instances: ' + result.instance_ids.map(i=>'#'+i).join(', ') : '0 matching instances.';
      else answer = ({no_matching_object:'No matching object in this map.',world_up_required:'Select a confirmed up direction for this relation.',unsupported_question:'This question is unsupported.',reference_not_found:'Reference object not found.'})[result.reason] || (result.status==='ambiguous'?'Choose the reference instance.':String(result.reason||result.status).replaceAll('_',' '));
    }
    el('sceneAnswer').textContent=answer;
    if (result.status === 'ambiguous') {
      for (const candidate of result.candidates || []) {
        const button = document.createElement('button'); button.type = 'button';
        button.textContent = `#${candidate.instance_id} · ${candidate.name || candidate.label}`;
        button.onclick = () => {
          const plan = JSON.parse(JSON.stringify(result.query));
          for (const condition of plan.conditions) if (condition.reference.label === result.reference.label) condition.reference = {instance_id: candidate.instance_id};
          run({query: plan});
        }; el('sceneCandidates').appendChild(button);
      }
    }
    if (result.status !== 'matched') return;
    window.scanQueryHighlight?.(result.instance_ids);
    const info = document.createElement('p'); info.textContent = T(`命中 ${result.count} 个预测实例。`,`${result.count} mapped instances.`);
    el('sceneEvidence').appendChild(info);
    for (const node of (result.objects || []).slice(0, 50)) {
      const row = document.createElement('div');
      const name = document.createElement('strong'); name.textContent = `#${node.instance_id} ${node.name || node.label}`;
      row.appendChild(name);
      const link = document.createElement('a'); link.href = `${base}/object.ply?kind=instance&id=${node.instance_id}`; link.textContent = T(' 导出物体',' Export object'); link.download = `instance-${node.instance_id}.ply`; row.appendChild(link);
      if (node.name_category_conflict) { const note = document.createElement('span'); note.textContent = T(' 名称与类别不一致',' Name differs from class'); row.appendChild(note); }
      if (!(node.evidence || []).length) { const note = document.createElement('span'); note.textContent = T(' · 无可用观察裁图',' · No observation crop available'); row.appendChild(note); }
      for (const [i, record] of (node.evidence || []).slice(0, 3).entries()) {
        const link = document.createElement('a');
        link.href = `${base}/api/evidence?instance_id=${node.instance_id}&index=${i}&context=${encodeURIComponent(result.context)}`;
        link.textContent = ` 观察帧 ${record.frame_id ?? i}`;
        link.onclick = event => { event.preventDefault(); const image = document.createElement('img'); image.alt = `实例 ${node.instance_id} 的原始观察`; image.src = link.href; image.onerror = () => { image.remove(); const note = document.createElement('span'); note.textContent = ' 证据文件已变化或不可用'; row.appendChild(note); }; row.appendChild(image); };
        row.appendChild(link);
      }
      el('sceneEvidence').appendChild(row);
    }
    for (const edge of (result.evidence || []).slice(0, 40)) {
      const row = document.createElement('div'); row.textContent = edge.relation ? `#${edge.source} — ${edge.relation} → #${edge.target}` : `#${edge.instance_id} 到 #${edge.reference_id}：${edge.centroid_distance_m.toFixed(3)} m`;
      el('sceneEvidence').appendChild(row);
    }
  }
  function syncQueryScene() {
    const next = JSON.stringify([currentSessionId,lastState?.scene_context,lastState?.status === 'completed']);
    if (next === identity) return;
    identity = next;
    cancelQuery();
    clear();
    el('sceneAnswer').textContent = T('查询范围为当前地图中的预测对象。','Search the objects recorded in this map.');
  }
  async function run(payload) {
    syncQueryScene();
    if (pending || lastState?.status !== 'completed') return;
    const sid = currentSessionId, context = lastState.scene_context, base = source();
    const request = new AbortController(); pending = request; el('sceneAsk').disabled = true; el('sceneAnswer').textContent = T('正在查询…','Searching…');
    try {
      const response = await fetch(base + '/api/query', {method:'POST', signal:request.signal, headers:{'Content-Type':'application/json','X-Scan-Token':token}, body:JSON.stringify({...payload,context,world_up:up()})});
      const data = await response.json(); if (pending !== request) return; if (!response.ok) throw Error(data.error || '查询失败');
      if (sid !== currentSessionId || context !== lastState?.scene_context || data.query_result.context !== context) throw Error('地图已切换，请重新查询。');
      apply(data.query_result, base);
    } catch (error) { if (pending === request) { clear(); el('sceneAnswer').textContent = error.message; } }
    finally { if (pending === request) { pending = null; el('sceneAsk').disabled = false; } }
  }
  el('sceneQuestionForm').onsubmit = event => { event.preventDefault(); run({question:el('sceneQuestion').value}); };
  el('sceneClear').onclick = () => { cancelQuery(); clear(); el('sceneAnswer').textContent = T('已清除查询高亮。','Highlights cleared.'); };
  el('sceneExport').onclick = async () => {
    try {
      const sid = currentSessionId, context = lastState.scene_context;
      const response = await fetch(source() + '/scene_graph.json' + (up() ? '?world_up=' + up().join(',') : ''));
      const graph = await response.json(); if (!response.ok) throw Error(graph.error);
      if (sid !== currentSessionId || graph.context !== context) throw Error('地图已更新，请重试。');
      const link = document.createElement('a');
      link.href = source() + '/scene_graph.json?context=' + encodeURIComponent(context) + (up() ? '&world_up=' + up().join(',') : '');
      link.download = sid + '-scene-graph.json'; link.click();
    } catch(error) { el('sceneAnswer').textContent = error.message; }
  };
  const timeline = document.createElement('form');
  timeline.id='memoryForm'; timeline.hidden=true;
  timeline.innerHTML='<label for="memoryTerm"></label><select id="memoryTerm"></select><label for="memoryFrame"></label><input id="memoryFrame" type="number" min="0" step="1" required><label for="memoryTrack"></label><input id="memoryTrack" type="number" min="1" step="1"><button id="memoryGo" type="submit"></button><div id="memoryOutput" role="status" aria-live="polite"></div>';
  panel.appendChild(timeline);
  let memoryIdentity='', memoryRequest=null;
  function syncMemory() {
    const terms=lastState?.memory_queries||[];
    const key=JSON.stringify([currentSessionId,lastState?.scene_context,terms]);
    if(key===memoryIdentity)return;
    memoryIdentity=key;memoryRequest?.abort();memoryRequest=null;
    timeline.hidden=!terms.length;
    el('memoryTerm').replaceChildren(...terms.map(t=>new Option(t,t)));
    el('memoryOutput').replaceChildren();el('memoryFrame').value='';el('memoryTrack').value='';el('memoryGo').disabled=false;
  }
  el('memoryTerm').onchange=()=>{
    memoryRequest?.abort();memoryRequest=null;
    el('memoryTrack').value='';el('memoryOutput').replaceChildren();el('memoryGo').disabled=false;
  };
  timeline.onsubmit=async event=>{
    event.preventDefault();memoryRequest?.abort();
    const request=new AbortController();memoryRequest=request;
    const context=lastState.scene_context;
    const args=new URLSearchParams({context,query:el('memoryTerm').value,frame_id:el('memoryFrame').value});
    if(el('memoryTrack').value)args.set('track_id',el('memoryTrack').value);
    el('memoryGo').disabled=true;el('memoryOutput').textContent=T('正在读取…','Loading…');
    try{
      const response=await fetch(source()+'/api/memory?'+args,{signal:request.signal});
      const result=await response.json();if(memoryRequest!==request)return;
      if(!response.ok||result.context!==lastState?.scene_context)throw Error(result.error||T('地图已更新','Map changed'));
      el('memoryOutput').replaceChildren();
      const output=el('memoryOutput');
      if(!result.objects.length)output.textContent=args.has('track_id')
        ?T('截至此帧没有该轨迹的观测。','No observation for this track by this frame.')
        :T('截至此帧尚未观察到该物体。','No observation by this frame.');
      let older=null;
      const newest=result.objects[0]?.last_seen.frame_id;
      for(const item of result.objects){
        let section=output;
        if(item.last_seen.frame_id<newest){
          if(!older){
            older=document.createElement('details');
            const heading=document.createElement('summary');
            heading.textContent=T('更早出现的轨迹','Tracks last seen earlier');
            older.appendChild(heading);output.appendChild(older);
          }
          section=older;
        }
        const p=document.createElement('p'), box=item.last_seen.bbox_xyxy;
        const visibility=item.visibility==='visible_now'?T('当前帧观测','Observed in this frame'):T('历史观测','Last seen');
        p.textContent=T('观测轨迹 #','Observation track #')+item.track_id+' · '+visibility+' · '+T('帧 ','frame ')+item.last_seen.frame_id+' · '+T('图像框 ','RGB box ')+box.join(', ');
        if(item.visibility==='last_seen'){
          const reasons={
            outside_view:T('旧位置投影在画面外','Previous position projects outside the view'),
            possible_occlusion:T('旧位置前方测得更近的表面，可能遮挡','A nearer surface may obscure the earlier position'),
            nearer_surface_unconfirmed:T('旧位置有更近表面，遮挡尚未确认','Nearer surface at prior position; occlusion unconfirmed'),
            nearer_surface_with_image_features:T('旧位置有更近表面，仍有图像特征可跟踪','Nearer surface at prior position with image features still tracked'),
            position_conflict:T('实测深度与旧位置持续冲突','Repeated depth conflict at the earlier position'),
            possible_depth_conflict:T('深度与旧位置有差异','Depth differs at the earlier position'),
            detector_not_sampled:T('此帧未运行该检测','Detection was not sampled on this frame'),
            not_reobserved:T('此帧未再次检出','No new detection on this frame'),
            depth_unavailable:T('缺少深度证据','Depth unavailable'),
            partially_in_view:T('旧位置部分在画面内','Previous position is partly in view'),
            position_unavailable:T('仅有历史图像位置','Historical image position only')
          };
          const seen=item.last_seen.timestamp_us, now=result.latest_processed?.timestamp_us;
          if(Number.isFinite(now)&&Number.isFinite(seen))p.append(' · '+((now-seen)/1e6).toFixed(2)+T(' 秒前',' s earlier'));
          if(reasons[item.reason])p.append(document.createElement('br'),reasons[item.reason]);
        }
        section.appendChild(p);
        for(const revisit of item.revisit_evidence||[]){
          const link=document.createElement('button');
          link.type='button';
          const evidence=revisit.witnesses?.[0]?.method;
          const label=evidence==='registered_neighborhood'
            ?T('查看邻近物体佐证的轨迹','View track matched by neighboring objects')
            :evidence==='registered_surface_features'
              ?T('查看物体及背景特征佐证的轨迹','View track matched by object and context features')
              :T('查看多视角验证的关联轨迹','View track linked by multiple views');
          link.textContent=label
            +' #'+revisit.linked_track_id+' · '+T('最后见于帧 ','last seen at frame ')+revisit.linked_last_seen.frame_id;
          link.onclick=()=>{el('memoryTrack').value=String(revisit.linked_track_id);timeline.requestSubmit();};
          section.appendChild(link);
        }
        if(item.rgb_available){
          const image=new Image();image.alt=T('原始观测画面','Original RGB observation');
          const imageArgs=new URLSearchParams({context,query:result.query,frame_id:item.last_seen.frame_id});
          const canvas=document.createElement('canvas');canvas.style.width='100%';canvas.hidden=true;
          canvas.setAttribute('role','img');canvas.setAttribute('aria-label',image.alt+' #'+item.last_seen.frame_id);
          image.onload=()=>{
            canvas.width=image.naturalWidth;canvas.height=image.naturalHeight;
            const ctx=canvas.getContext('2d');ctx.drawImage(image,0,0);ctx.strokeStyle='#ffcc41';
            ctx.lineWidth=Math.max(2,canvas.width/320);ctx.strokeRect(box[0],box[1],box[2]-box[0],box[3]-box[1]);canvas.hidden=false;
          };
          const details=document.createElement('details'),summary=document.createElement('summary');
          summary.textContent=T('查看原始观察','View original observation')+' · '+T('帧 ','frame ')+item.last_seen.frame_id;
          details.append(summary,canvas);section.appendChild(details);
          const url=source()+'/api/memory-image?'+imageArgs;
          details.ontoggle=()=>{if(details.open&&!image.hasAttribute('src'))image.src=url;};
          details.open=result.objects.length===1;
        }
      }
    }catch(error){if(memoryRequest===request)el('memoryOutput').textContent=error.message;}
    finally{if(memoryRequest===request){el('memoryGo').disabled=false;memoryRequest=null;}}
  };
  function translate() {
    for (const [selector,zh,en] of [
      ['.card-heading strong','场景查询','Scene query'],['label[for=sceneQuestion]','用一句话查找物体','Find objects in this map'],
      ['label[for=sceneUp]','已确认的地图向上方向','Confirmed up direction'],['#sceneUp option','尚未确定','Unspecified'],
      ['#sceneAsk','查询','Search'],['#sceneClear','清除高亮','Clear highlights'],['#sceneExport','导出场景图','Export scene graph'],
      ['.query-hint','可以按名称、实例编号或空间关系查询。','Search by name, instance ID or spatial relation.']
    ]) panel.querySelector(selector).textContent=T(zh,en);
    timeline.querySelector('label[for=memoryTerm]').textContent=T('查看历史观测','Observation history');
    timeline.querySelector('label[for=memoryFrame]').textContent=T('回看到第几帧','As of frame');
    timeline.querySelector('label[for=memoryTrack]').textContent=T('指定轨迹编号（可选）','Track ID (optional)');
    el('memoryGo').textContent=T('查看记忆','Recall object');
    el('sceneQuestion').placeholder=T('桌子附近有哪些椅子','Chairs near a table');
    el('queryClose').setAttribute('aria-label', T('关闭查询','Close query'));
    toggle.textContent=T('查询','Search');retry.textContent=T('使用已保存数据重新处理','Reprocess saved capture');
  }
  translate();window.translateScanQuery=translate;
  setInterval(() => {
    syncMemory();
    const available = lastState?.status === 'completed'; panel.hidden = !available; toggle.hidden = !available;
    retry.hidden = EMBED || !lastState?.can_reprocess || ['starting','recording','stopping','mapping','cancelling'].includes(lastState?.status);
    syncQueryScene();
  }, 400);
})();
