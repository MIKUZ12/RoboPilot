// Run with a local Chromium, Puppeteer Core and a directory of finished offline reports.
import { join } from 'node:path'
import { pathToFileURL } from 'node:url'
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import assert from 'node:assert/strict'
const dep = process.env.QA_MODULES
const {default: puppeteer} = dep ?
    await import(join(dep,'puppeteer-core/lib/puppeteer/puppeteer-core.js'))
        .catch(()=>import(join(dep,'puppeteer-core/lib/esm/puppeteer/puppeteer-core.js'))) :
    await import('puppeteer-core')
let args = ['--autoplay-policy=no-user-gesture-required','--lang=zh-CN','--disable-background-timer-throttling','--disable-renderer-backgrounding']
if (dep) {
    const {default:chromium}=await import(join(dep,'@sparticuz/chromium/build/esm/index.js'))
        .catch(()=>import(join(dep,'@sparticuz/chromium/build/index.js')))
    args=[...chromium.args,...args]
}
const base=process.argv[2], dest=process.argv[3], pattern=process.argv[4]||''
const browser=await puppeteer.launch({headless:true,args,executablePath:process.env.CHROME_BIN})
try {
 const page=await browser.newPage(), errors=[]
 page.on('pageerror',err=>errors.push(String(err)))
 page.on('request',r=>{if(/^https?:/.test(r.url()))errors.push(r.url())})
 await page.setOfflineMode(true)
 await page.setViewport({width:1340,height:1100,deviceScaleFactor:1})
 await page.goto(pathToFileURL(join(base,'RoboTwin_Handoff_Examples.html')).href,{waitUntil:'domcontentloaded'})
 for (let i=0;i<3;i++){
  await page.evaluate(n=>document.querySelectorAll('#tabs button')[n].click(),i)
  await page.waitForFunction(()=>!document.querySelector('#run').disabled&&[...document.querySelectorAll('video')].every(v=>v.readyState>=2&&!v.seeking))
  const x=await page.evaluate(async()=>{
   const get=id=>document.getElementById(id),vs=[get('left'),get('right')],durations=vs.map(v=>v.duration)
   get('switch').click()
   const start=vs.map(v=>v.currentTime)
   get('run').click()
   await new Promise(r=>setTimeout(r,750))
   get('run').click()
   const end=vs.map(v=>v.currentTime)
   return {durations,start,end,case:get('meta').textContent,stats:get('metrics').textContent,error:vs.some(v=>v.error)}
  })
  console.log(JSON.stringify(x))
  assert(!x.error&&x.start.every(t=>t===(i?3.2:6.4))&&x.end.every(t=>t>x.start[0]+.1)&&Math.abs(x.end[1]-x.end[0])<.2)
  if(i===0)await page.screenshot({path:join(dest,'example.png')})
 }
 await page.setViewport({width:390,height:900,deviceScaleFactor:1})
 const overflow=await page.evaluate(()=>document.documentElement.scrollWidth-innerWidth)
 assert(overflow===0,String(overflow))
 assert(!errors.length,JSON.stringify(errors))
 console.log('OFFLINE / 6 verified / mobile passed')
} finally {await browser.close()}
