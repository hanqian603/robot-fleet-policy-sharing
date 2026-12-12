const {chromium}=require('playwright');
const {pathToFileURL}=require('node:url');
const assert=require('node:assert/strict');
const path=require('node:path');
(async()=>{
 const [exe,file,screenshot]=process.argv.slice(2);
 const browser=await chromium.launch({executablePath:exe,headless:true});
 try{
  const page=await browser.newPage({viewport:{width:1120,height:900}});
  const errors=[];
  page.on('pageerror',e=>errors.push(e.message));
  await page.goto(pathToFileURL(path.resolve(file)).href);
  await page.evaluate(()=>document.fonts.ready);
  assert.deepEqual(errors,[]);
  for(const [selector,n] of [['#scores tr',8],['#perf tr',3],['#tests button',16],['#seeds button',50]]){
   assert.equal(await page.locator(selector).count(),n);
  }
  if(screenshot)await page.screenshot({path:screenshot,fullPage:true});
  assert.equal(await page.evaluate(()=>{
   let n=0;
   for(const d of tests){
    $('ref').value=d.ref;$('task').value=d.task;update();
    if($('seeds').querySelectorAll('.win').length!==d.wins||$('seeds').querySelectorAll('.loss').length!==d.losses)throw Error(d.task+d.ref);
    n++;
   }
   return n;
  }),28);
  await page.locator('#tests button').first().click();
  assert.equal(await page.inputValue('#task'),'T1');
  assert.equal(await page.inputValue('#ref'),'D1');
  await page.locator('#scores button').nth(1).click();
  await page.locator('#seeds button').last().click();
  assert.match(await page.textContent('#detail'),/T1.*190169.*M.*S/);
  for(const width of [320,390,860,1120]){
   await page.setViewportSize({width,height:760});
   assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
  }
  assert.deepEqual(errors,[]);
  console.log('PASS 28 paired comparisons, 16 interventions, 50 layouts, 4 viewport widths');
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
