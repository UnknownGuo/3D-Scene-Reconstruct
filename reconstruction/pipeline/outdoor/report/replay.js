const actionLabels={plane:'平屋面或单坡',hip:'四坡',gable:'双坡',facets:'复合折面',retain:'保留原状',abstain:'放弃',request_coverage:'建议补拍',keep:'保留',revert:'撤回',retry:'再核对',project_rgb:'投影原片',neutral:'中性色',add_eaves:'应用出檐',keep_existing:'沿用原檐',rollback:'回退',skip:'跳过',mark_all:'标记全部',first_only:'只标首项',commit:'提交'};
function actionName(x){
 return x.startsWith('row_')?'第 '+x.slice(4)+' 行':(actionLabels[x]||x);
}
const stepGuide={
 choose_subject:['从可见建筑中选一处','按行排列。普通建筑展示两张不同角度的照片，大跨度分区另有俯视投影。选择后还要检查深度支持。'],
 select_roof:['判断屋顶类型','根据不同视角提出优先尝试的屋面。几何工具将用深度、轮廓与复杂度排除不合格提议。'],
 compare_roofs:['比较通过几何检查的屋面','每行从左到右为照片、叠加的屋面折线、按坡向着色的几何。只允许从当前仍可选的类型中决定。'],
 review_roof:['从另一视角复查','每行依次为照片、原几何及提议的屋面。查看外缘、屋脊和整体体量。明确撤回后不继续尝试同一项。'],
 inspect_projected_creases:['补看屋缘与折线','左为照片，中为原始轮廓，右为修改方案。金色轮廓和青色折线对应向相机投影后的几何。只允许一次补看。'],
 cornice:['判断出檐和墙面','对比照片、当前模型和立面点支持的墙体退距。数值约束仍可否决这项提议。'],
 select_surface:['选择外观来源','判断原片是否能支持屋面及可见墙体的外观。遮挡处保留中性色。'],
 review_surface:['复核照片贴图','左为反馈照片，中为当前外观，右为投影后的模型。还需满足直接覆盖和颜色差门槛。'],
 panel_regions:['选择有证据的窗区','每行是同一片立面在两个不同视角的照片。允许分割共面区域，不生成虚构的窗洞。'],
 final_review:['整体复核','对照照片、初始体块和拟交付结果。仍可回退到未修改的几何。保存后还须重开检查。'],
 survey:['检查可用覆盖','没有合格建筑候选时只能结束或建议补充覆盖。']
};
function timeline(s){
 const r=s.agent.replay;
 if(!r||!r.calls.length)return '';
 return '<details class="trace"><summary>回放 Agent 的 '+fmt(r.calls.length)+' 次图像判断</summary><div id="steps" class="switch">'+r.calls.map((p,i)=>'<button type="button" data-step="'+i+'" aria-label="第 '+(i+1)+' 步">'+(i+1)+'</button>').join('')+'</div><div class="grid" id="traceBody"></div><p class="note">按实际调用顺序展示发给模型的图片、允许的动作与实际选择。格式无效的回答有 '+fmt(r.rejected.length)+' 次。耗时只计该次模型请求，几何工具和排队时间另计。最终保留与回退结果见下方记录。<a href="建筑精修框架.md">框架与接入说明</a></p></details>';
}
function bindTimeline(s){
 const list=document.querySelectorAll('#steps [data-step]');
 if(!list.length)return;
 function view(i){
  list.forEach((b,k)=>{b.classList.toggle('on',i===k);b.setAttribute('aria-pressed',String(i===k))});
  const r=s.agent.replay,t=r.calls[i],n=stepGuide[t.stage]||[t.stage,''];
  const tags=t.allowed.map(k=>'<span class="tool'+(k===t.selected?' picked':'')+'">'+esc(actionName(k))+'</span>').join('');
  let text='<div>'+t.media.map(m=>pic(s.files[m],'实际模型输入图')).join('')+'</div><div><div class="k">步骤 '+fmt(i+1)+' / '+fmt(list.length)+'</div><h3>'+esc(n[0])+'</h3><p>'+esc(n[1])+'</p><p>本次可选动作</p><div class="switch">'+tags+'</div><p class="brief">模型选择了 <strong>'+esc(actionName(t.selected))+'</strong>　·　'+fmt(t.seconds,2)+' 秒</p>';
  text+='<div class="switch"><button id="prevStep" type="button"'+(i?'':' disabled')+'>← 上一步</button><button id="nextStep" type="button"'+(i+1<list.length?'':' disabled')+'>下一步 →</button></div></div>';
  $('#traceBody').innerHTML=text;
  $('#prevStep').onclick=()=>{if(i)view(i-1)};
  $('#nextStep').onclick=()=>{if(i+1<list.length)view(i+1)};
 }
 list.forEach((b,i)=>b.onclick=()=>view(i));view(0);
}
