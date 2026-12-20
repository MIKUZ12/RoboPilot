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
mkdirSync(dest,{recursive:true})
const browser=await puppeteer.launch({headless:true,args,executablePath:process.env.CHROME_BIN})
try{
 const page=await browser.newPage(),errors=[]
 page.on('pageerror',e=>errors.push(e.message))
 page.on('request',r=>{if(/^https?:/.test(r.url()))errors.push('network')})
 await page.setOfflineMode(true)
 await page.setViewport({width:1390,height:1080,deviceScaleFactor:1})
 await page.goto(pathToFileURL(join(base,'RoboTwin_Terra_Timing.html')).href,{waitUntil:'domcontentloaded'})
 await page.waitForFunction(()=>document.querySelector('#list button'))
 const n=await page.evaluate(()=>{
  const $=id=>document.getElementById(id),d=JSON.parse($('data').textContent)
  const verifyList=x=>{if($('list').childElementCount!==x)throw Error('incorrect events')}
  verifyList(d.events.length)
  for(const [i,t] of d.bins.entries()){
   $('timebars').children[i].click()
   verifyList(d.events.filter(r=>r.time_bin===t&&r.entry==='1').length)
  }
  for(const b of document.querySelectorAll('#whybody button')){
   b.click()
   verifyList(d.events.filter(r=>r.code===$('cause').value).length)
  }
  $('clear').click();verifyList(d.events.length);window.scrollTo(0,0)
  return d.events.length
 })
 console.log(n,'events')
 await page.screenshot({path:join(dest,'timing-top.png')})
 for(const i of [0,1]){
  await page.evaluate(i=>{document.getElementById('case'+i).click();document.querySelector('#example').scrollIntoView()},i)
  await page.waitForFunction(()=>!document.getElementById('play').disabled&&[...document.querySelectorAll('video')].every(v=>v.readyState>=2&&!v.seeking))
  const response=await page.evaluate(async()=>{
   const $=id=>document.getElementById(id)
   $('cut').click()
   $('play').click()
   await new Promise(r=>setTimeout(r,900))
   $('play').click()
   return [...document.querySelectorAll('video')].map(p=>p.currentTime)
  })
  console.log('synchronous play',response)
  assert(Math.abs(response[1]-response[0])<.2&&response[0]>3.4)
  await page.screenshot({path:join(dest,'timing-example'+i+'.png')})
  await page.evaluate(()=>document.getElementById('goto').click())
  assert(await page.evaluate(()=>document.querySelectorAll('#list button').length>0))
 }
 for(const width of [1390,390]){
  await page.setViewport({width,height:920,deviceScaleFactor:1})
  for(const name of ['physical','log']){
   const overflow=await page.evaluate(name=>{document.getElementById(name).scrollIntoView();return document.documentElement.scrollWidth-innerWidth},name)
   assert(overflow<=1,'overflow '+overflow)
   await page.screenshot({path:join(dest,'timing-'+name+'-'+width+'.png')})
  }
 }
 assert(!errors.length,JSON.stringify(errors))
 console.log('OK offline, desktop, mobile, selection, video')
}finally{await browser.close()}
