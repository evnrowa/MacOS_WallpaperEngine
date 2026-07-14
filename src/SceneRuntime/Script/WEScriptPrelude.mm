#import "WEScriptPrelude.h"

namespace SceneRuntime {

NSString* WEScriptCompatibilityPrelude() {
    return @"\
    (function(){\
      function def(obj,name,fn){try{if(obj&&!Object.prototype.hasOwnProperty.call(obj,name))Object.defineProperty(obj,name,{value:fn,writable:true,configurable:true});}catch(e){}}\
      function num(v){v=Number(v);return isFinite(v)?v:0;}\
      function has(o,k){return o&&typeof o==='object'&&k in o;}\
      function comp(o,k,d){return (typeof o==='number')?o:(has(o,k)?o[k]:d);}\
      function v2(x,y){return new Vec2(num(x),num(y));}\
      function v3(x,y,z){return new Vec3(num(x),num(y),num(z));}\
      function v4(x,y,z,w){return new Vec4(num(x),num(y),num(z),num(w));}\
      function clamp1(v,a,b){return Math.min(num(b),Math.max(num(a),num(v)));}\
      function mix1(a,b,t){return num(a)+(num(b)-num(a))*num(t);}\
      function dotN(self,o,keys){var s=0;for(var i=0;i<keys.length;i++)s+=num(self[keys[i]])*num(comp(o,keys[i],0));return s;}\
      function lenN(self,keys){return Math.sqrt(dotN(self,self,keys));}\
      function distN(self,o,keys){var s=0;for(var i=0;i<keys.length;i++){var d=num(self[keys[i]])-num(comp(o,keys[i],0));s+=d*d;}return Math.sqrt(s);}\
      function reflectN(self,n,keys,make){var d=dotN(self,n,keys);var vals=[];for(var i=0;i<keys.length;i++)vals.push(num(self[keys[i]])-2*d*num(comp(n,keys[i],0)));return make.apply(null,vals);}\
      if(typeof Vec2==='function'){\
        def(Vec2.prototype,'sub',Vec2.prototype.subtract);def(Vec2.prototype,'mul',Vec2.prototype.multiply);def(Vec2.prototype,'div',Vec2.prototype.divide);\
        def(Vec2.prototype,'dot',function(o){return dotN(this,o,['x','y']);});\
        def(Vec2.prototype,'distance',function(o){return distN(this,o,['x','y']);});\
        def(Vec2.prototype,'mix',function(o,t){return v2(mix1(this.x,comp(o,'x',o),t),mix1(this.y,comp(o,'y',o),t));});\
        def(Vec2.prototype,'clamp',function(a,b){return v2(clamp1(this.x,comp(a,'x',a),comp(b,'x',b)),clamp1(this.y,comp(a,'y',a),comp(b,'y',b)));});\
        def(Vec2.prototype,'reflect',function(n){return reflectN(this,n,['x','y'],v2);});\
        def(Vec2.prototype,'abs',function(){return v2(Math.abs(this.x),Math.abs(this.y));});\
      }\
      if(typeof Vec3==='function'){\
        def(Vec3.prototype,'sub',Vec3.prototype.subtract);def(Vec3.prototype,'mul',Vec3.prototype.multiply);def(Vec3.prototype,'div',Vec3.prototype.divide);\
        def(Vec3.prototype,'dot',function(o){return dotN(this,o,['x','y','z']);});\
        def(Vec3.prototype,'cross',function(o){return v3(this.y*comp(o,'z',0)-this.z*comp(o,'y',0),this.z*comp(o,'x',0)-this.x*comp(o,'z',0),this.x*comp(o,'y',0)-this.y*comp(o,'x',0));});\
        def(Vec3.prototype,'distance',function(o){return distN(this,o,['x','y','z']);});\
        def(Vec3.prototype,'mix',function(o,t){return v3(mix1(this.x,comp(o,'x',o),t),mix1(this.y,comp(o,'y',o),t),mix1(this.z,comp(o,'z',o),t));});\
        def(Vec3.prototype,'clamp',function(a,b){return v3(clamp1(this.x,comp(a,'x',a),comp(b,'x',b)),clamp1(this.y,comp(a,'y',a),comp(b,'y',b)),clamp1(this.z,comp(a,'z',a),comp(b,'z',b)));});\
        def(Vec3.prototype,'reflect',function(n){return reflectN(this,n,['x','y','z'],v3);});\
        def(Vec3.prototype,'abs',function(){return v3(Math.abs(this.x),Math.abs(this.y),Math.abs(this.z));});\
      }\
      if(typeof Vec4==='function'){\
        def(Vec4.prototype,'add',function(o){return (typeof o==='number')?v4(this.x+o,this.y+o,this.z+o,this.w+o):v4(this.x+comp(o,'x',0),this.y+comp(o,'y',0),this.z+comp(o,'z',0),this.w+comp(o,'w',0));});\
        def(Vec4.prototype,'subtract',function(o){return (typeof o==='number')?v4(this.x-o,this.y-o,this.z-o,this.w-o):v4(this.x-comp(o,'x',0),this.y-comp(o,'y',0),this.z-comp(o,'z',0),this.w-comp(o,'w',0));});\
        def(Vec4.prototype,'sub',Vec4.prototype.subtract);\
        def(Vec4.prototype,'multiply',function(o){return (typeof o==='number')?v4(this.x*o,this.y*o,this.z*o,this.w*o):v4(this.x*comp(o,'x',1),this.y*comp(o,'y',1),this.z*comp(o,'z',1),this.w*comp(o,'w',1));});\
        def(Vec4.prototype,'mul',Vec4.prototype.multiply);\
        def(Vec4.prototype,'divide',function(o){return (typeof o==='number')?v4(this.x/o,this.y/o,this.z/o,this.w/o):v4(this.x/comp(o,'x',1),this.y/comp(o,'y',1),this.z/comp(o,'z',1),this.w/comp(o,'w',1));});\
        def(Vec4.prototype,'div',Vec4.prototype.divide);\
        def(Vec4.prototype,'length',function(){return lenN(this,['x','y','z','w']);});\
        def(Vec4.prototype,'normalize',function(){var l=this.length();return l>0?this.divide(l):v4(0,0,0,0);});\
        def(Vec4.prototype,'copy',function(){return v4(this.x,this.y,this.z,this.w);});\
        def(Vec4.prototype,'dot',function(o){return dotN(this,o,['x','y','z','w']);});\
        def(Vec4.prototype,'distance',function(o){return distN(this,o,['x','y','z','w']);});\
        def(Vec4.prototype,'mix',function(o,t){return v4(mix1(this.x,comp(o,'x',o),t),mix1(this.y,comp(o,'y',o),t),mix1(this.z,comp(o,'z',o),t),mix1(this.w,comp(o,'w',o),t));});\
        def(Vec4.prototype,'clamp',function(a,b){return v4(clamp1(this.x,comp(a,'x',a),comp(b,'x',b)),clamp1(this.y,comp(a,'y',a),comp(b,'y',b)),clamp1(this.z,comp(a,'z',a),comp(b,'z',b)),clamp1(this.w,comp(a,'w',a),comp(b,'w',b)));});\
      }\
      if(typeof Mat3!=='function'){globalThis.Mat3=function(v){this.m=Array.isArray(v)?v.slice(0,9):[1,0,0,0,1,0,0,0,1];};Mat3.identity=function(){return new Mat3();};}\
      if(typeof Mat4!=='function'){globalThis.Mat4=function(v){this.m=Array.isArray(v)?v.slice(0,16):[1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1];};Mat4.identity=function(){return new Mat4();};}\
      if(globalThis.WEMath){var oldMix=globalThis.WEMath.mix;globalThis.WEMath.mix=function(a,b,t){if(a&&typeof a.mix==='function')return a.mix(b,t);return oldMix(a,b,t);};globalThis.WEMath.lerp=globalThis.WEMath.mix;}\
      try{Object.defineProperty(globalThis.engine,'AUDIO_RESOtime_switchingION_16',{value:16,writable:true,configurable:true});}catch(e){}\
      (function(){var prior=globalThis.localStorage&&globalThis.localStorage.__s?globalThis.localStorage.__s:{};\
        globalThis.localStorage={__s:prior,LOCATION_SCREEN:0,LOCATION_MACHINE:1,LOCATION_GLOBAL:2,\
          get length(){return Object.keys(this.__s).length;},\
          key:function(i){var a=Object.keys(this.__s);return a[i]===undefined?null:a[i];},\
          getItem:function(k){var v=this.__s[String(k)];return v===undefined?null:String(v);},\
          setItem:function(k,v){this.__s[String(k)]=String(v);},\
          get:function(k){var v=this.__s[String(k)];return v===undefined?null:v;},\
          set:function(k,v){this.__s[String(k)]=v;},\
          removeItem:function(k){delete this.__s[String(k)];},remove:function(k){delete this.__s[String(k)];},\
          clear:function(){this.__s={};}};\
      })();\
      /* Shared helper classes are declared inside an object's script wrapper, so their\
         constructors close over that declaring object's thisObject/thisLayer. Wallpaper\
         event buses expect Listener and Event instances to carry the context of the script\
         that registers or constructs them instead. Patch the generic shared dispatcher at\
         its API boundary; this keeps cross-layer listeners source-correct without knowing\
         wallpaper-specific ids or names. */\
      globalThis.__patchSharedEventContext=function(){try{\
        var sharedObj=globalThis.shared;if(!sharedObj)return;\
        var dispatcher=sharedObj.eventDispatcher;\
        if(dispatcher&&typeof dispatcher.registerListener==='function'&&!dispatcher.__hostContextPatched){\
          var registerListener=dispatcher.registerListener;\
          dispatcher.registerListener=function(){\
            var args=Array.prototype.slice.call(arguments);\
            var ctx=(typeof __currentScriptContext==='function')?__currentScriptContext():null;\
            var result=registerListener.apply(this,args);\
            try{var eventType=this.eventTypes&&this.eventTypes.get(args[0]);\
              var listener=eventType&&eventType.listeners&&eventType.listeners.get(args[1]);\
              if(listener&&ctx&&ctx.obj>=0){\
                listener.thisObject=__makeHost('thisObject',ctx.obj);\
                listener.thisLayer=__makeHost('thisLayer',ctx.obj);\
              }}catch(e){}\
            return result;\
          };\
          dispatcher.__hostContextPatched=true;\
        }\
        var EventCtor=sharedObj.Event;\
        if(typeof EventCtor==='function'&&!EventCtor.__hostContextPatched){\
          var WrappedEvent=new Proxy(EventCtor,{construct:function(target,args){\
            var event=Reflect.construct(target,args);\
            var ctx=(typeof __currentScriptContext==='function')?__currentScriptContext():null;\
            if(event&&ctx&&ctx.obj>=0){\
              event.srcObject=__makeHost('thisObject',ctx.obj);\
              event.srcLayer=__makeHost('thisLayer',ctx.obj);\
            }\
            return event;\
          }});\
          WrappedEvent.__hostContextPatched=true;\
          sharedObj.Event=WrappedEvent;\
        }\
      }catch(e){}};\
      function layerFromId(id){id=Number(id);return isFinite(id)&&id>=0?__makeHost('thisLayer',id):__makeHost('thisLayer',-1);}\
      if(globalThis.thisScene){\
        function mat4FromNative(v){return new Mat4((v&&v.m)||v||[]);}\
        function destroyLayerArg(v){return (v&&typeof v==='object'&&v.__objId!==undefined)?v.__objId:v;}\
        thisScene.enumerateLayers=function(){var ids=(typeof __layerIds==='function')?__layerIds():[];var out=[];for(var i=0;i<ids.length;i++)out.push(layerFromId(ids[i]));return out;};\
        thisScene.sortLayer=function(layer,anchor,mode){return (typeof __sortLayer==='function')?__sortLayer(destroyLayerArg(layer),destroyLayerArg(anchor),mode):0;};\
        thisScene.destroyLayer=function(layer){return (typeof __destroyLayer==='function')?__destroyLayer(destroyLayerArg(layer)):0;};\
        thisScene.getCameraTransforms=function(){var t=(typeof __sceneGetCameraTransforms==='function')?__sceneGetCameraTransforms():null;return {view:mat4FromNative(t&&t.view),projection:mat4FromNative(t&&t.projection),viewProjection:mat4FromNative(t&&t.viewProjection)};};\
        thisScene.setCameraTransforms=function(t){return (typeof __sceneSetCameraTransforms==='function')?__sceneSetCameraTransforms(t||{}):0;};\
        globalThis.__sceneListeners=globalThis.__sceneListeners||{};\
        globalThis.__emitSceneEvent=function(name,arg){var a=globalThis.__sceneListeners[String(name||'')]||[];for(var i=0;i<a.length;i++){try{a[i](arg);}catch(e){}}};\
        thisScene.on=function(name,fn){name=String(name||'');if(typeof fn!=='function')return function(){};var a=globalThis.__sceneListeners[name]||(globalThis.__sceneListeners[name]=[]);a.push(fn);return function(){var b=globalThis.__sceneListeners[name]||[];globalThis.__sceneListeners[name]=b.filter(function(x){return x!==fn;});};};\
        thisScene.off=function(name,fn){name=String(name||'');var a=globalThis.__sceneListeners[name]||[];globalThis.__sceneListeners[name]=fn?a.filter(function(x){return x!==fn;}):[];};\
        thisScene.emit=function(name,arg){globalThis.__emitSceneEvent(name,arg);};\
        if(!Object.prototype.hasOwnProperty.call(thisScene,'timeVarying'))thisScene.timeVarying=false;\
        if(!globalThis.scene)globalThis.scene=globalThis.thisScene;\
      }\
      var prevInput=globalThis.input;\
      globalThis.input=new Proxy({}, {get:function(t,k){\
        if(typeof k==='symbol')return undefined;\
        if(k==='cursorWorldPosition')return prevInput&&prevInput.cursorWorldPosition!==undefined?prevInput.cursorWorldPosition:new Vec3(0,0,0);\
        if(k==='cursorPosition')return prevInput&&prevInput.cursorPosition!==undefined?prevInput.cursorPosition:new Vec2(0.5,0.5);\
        if(k==='cursorScreenPosition'){var p=prevInput&&prevInput.cursorPosition!==undefined?prevInput.cursorPosition:new Vec2(0.5,0.5);var s=engine.screenResolution;return new Vec2(p.x*s.x,p.y*s.y);}\
        if(k==='cursorLeftDown'||k==='cursorPrimaryDown')return !!globalThis.__pointerButtonDown;\
        if(k==='cursorRightDown'||k==='cursorMiddleDown')return false;\
        if(k==='isMouseButtonDown'||k==='isButtonDown')return function(){return !!globalThis.__pointerButtonDown;};\
        if(k==='mouseButtons'||k==='buttons')return {left:!!globalThis.__pointerButtonDown,primary:!!globalThis.__pointerButtonDown};\
        if(k in t)return t[k];if(typeof __rechit==='function')__rechit('MISSING input.'+String(k));return 0;\
      }});\
    })();\
    ";
}

} // namespace SceneRuntime
