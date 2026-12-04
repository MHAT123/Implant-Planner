# Renders the screenshot views from the public sample CBCT (test-data/pre_*.nii.gz) and the
# placement output (placement/pre/). Paths below are where those files were in the build sandbox;
# edit them to run elsewhere.
import sys, numpy as np, SimpleITK as sitk, vtk
from scipy import ndimage
from vtk.util import numpy_support as ns
OUT="/tmp/r3d_out"
a=sitk.GetArrayFromImage(sitk.ReadImage("/tmp/td/pre_labels.nii.gz"))  # z,y,x
def surface(label, sigma=1.0, iters=25, pb=0.08, dec=0.5, close=0):
    m=(a==label)
    if close: m=ndimage.binary_closing(m, iterations=close)
    zz,yy,xx=np.nonzero(m); p=4
    z0,y0,x0=max(zz.min()-p,0),max(yy.min()-p,0),max(xx.min()-p,0)
    sub=m[z0:zz.max()+p+1, y0:yy.max()+p+1, x0:xx.max()+p+1].astype(np.float32)
    sub=ndimage.gaussian_filter(sub, sigma)
    img=vtk.vtkImageData(); img.SetDimensions(sub.shape[2],sub.shape[1],sub.shape[0])
    img.SetSpacing(.5,.5,.5); img.SetOrigin(x0*.5,y0*.5,z0*.5)
    img.GetPointData().SetScalars(ns.numpy_to_vtk(sub.ravel(), deep=True))
    fe=vtk.vtkFlyingEdges3D(); fe.SetInputData(img); fe.SetValue(0,0.5); fe.ComputeNormalsOff()
    conn=vtk.vtkPolyDataConnectivityFilter(); conn.SetInputConnection(fe.GetOutputPort()); conn.SetExtractionModeToAllRegions()
    dc=vtk.vtkQuadricDecimation(); dc.SetInputConnection(fe.GetOutputPort()); dc.SetTargetReduction(dec)
    ws=vtk.vtkWindowedSincPolyDataFilter(); ws.SetInputConnection(dc.GetOutputPort())
    ws.SetNumberOfIterations(iters); ws.SetPassBand(pb); ws.NormalizeCoordinatesOn(); ws.BoundarySmoothingOff(); ws.FeatureEdgeSmoothingOff(); ws.NonManifoldSmoothingOn()
    nm=vtk.vtkPolyDataNormals(); nm.SetInputConnection(ws.GetOutputPort()); nm.SplittingOff(); nm.ConsistencyOn(); nm.AutoOrientNormalsOn() if False else None
    nm.Update(); pd=nm.GetOutput(); print("label",label,pd.GetNumberOfPolys(), pd.GetBounds()); return pd
def actor(pd, hexc, op, spec=0.15, sp=20, amb=0.08, dif=0.85):
    m=vtk.vtkPolyDataMapper(); m.SetInputData(pd); m.ScalarVisibilityOff()
    ac=vtk.vtkActor(); ac.SetMapper(m); p=ac.GetProperty()
    c=[int(hexc[i:i+2],16)/255 for i in (1,3,5)]; p.SetColor(c); p.SetOpacity(op)
    p.SetInterpolationToPhong(); p.SetSpecular(spec); p.SetSpecularPower(sp); p.SetAmbient(amb); p.SetDiffuse(dif)
    return ac
AX=[(113.0,72.5),(68.77,69.53)]
def fade_teeth(pd, base=0.85):
    P=ns.vtk_to_numpy(pd.GetPoints().GetData())
    d=np.min([np.hypot(P[:,0]-cx,P[:,1]-cy) for cx,cy in AX],axis=0)
    t=np.clip((d-4.5)/5.0,0,1); t=t*t*(3-2*t)
    al=0.15+(base-0.15)*t
    c=np.zeros((len(P),4),np.uint8); c[:,:3]=[0xEE,0xE9,0xDC]; c[:,3]=(al*255).astype(np.uint8)
    arr=ns.numpy_to_vtk(c,deep=True); arr.SetName("rgba"); pd.GetPointData().SetScalars(arr)
mand=surface(2, sigma=1.0, dec=0.6)
teeth=surface(4, sigma=0.8, dec=0.5)
canal=surface(5, sigma=0.7, dec=0.2, iters=30)
fade_teeth(teeth)
acts=[actor(mand,"#D9D4C7",0.35,0.12,15,0.28,0.9), actor(teeth,"#EEE9DC",1.0,0.25,30,0.15,0.85), actor(canal,"#F2C14E",1.0,0.3,25)]
for t in ("36","46"):
    r=vtk.vtkSTLReader(); r.SetFileName(f"/mnt/project-files/implant-planner/placement/pre/implant_{t}.stl")
    nm=vtk.vtkPolyDataNormals(); nm.SetInputConnection(r.GetOutputPort()); nm.SetFeatureAngle(40); nm.Update()
    a_=actor(nm.GetOutput(),"#C9D1D9",1.0,0.8,60,0.12,0.75); a_.GetProperty().SetSpecularColor(1,1,1); acts.append(a_)
# draw opaque first then translucent (depth peeling handles sorting)
ren=vtk.vtkRenderer(); ren.SetBackground(0,0,0); ren.GradientBackgroundOff()
tm=acts[1].GetMapper(); tm.ScalarVisibilityOn(); tm.SetColorModeToDirectScalars(); tm.SetScalarModeToUsePointData()
for ac in acts[2:]: ren.AddActor(ac)
for ac in acts[:2]: ren.AddActor(ac)
ren.SetUseDepthPeeling(1); ren.SetMaximumNumberOfPeels(12); ren.SetOcclusionRatio(0.0)
ren.AutomaticLightCreationOff()
rw=vtk.vtkRenderWindow(); rw.SetOffScreenRendering(1); rw.SetSize(1200,1200); rw.SetMultiSamples(0); rw.SetAlphaBitPlanes(1)
rw.AddRenderer(ren); ren.SetUseFXAA(True)
b=mand.GetBounds(); C=np.array([(b[0]+b[1])/2,(b[2]+b[3])/2,(b[4]+b[5])/2])
def lights(cam):
    ren.RemoveAllLights()
    key=vtk.vtkLight(); key.SetLightTypeToCameraLight(); key.SetPosition(-0.6,1.0,1.0); key.SetFocalPoint(0,0,0); key.SetIntensity(1.05)
    fill=vtk.vtkLight(); fill.SetLightTypeToCameraLight(); fill.SetPosition(0.9,-0.4,0.6); fill.SetFocalPoint(0,0,0); fill.SetIntensity(0.45)
    ren.AddLight(key); ren.AddLight(fill)
def shoot(name, d, up, fill=0.85, center=None):
    cam=ren.GetActiveCamera(); d=np.array(d,float); d/=np.linalg.norm(d)
    fp=C if center is None else np.array(center)
    cam.SetFocalPoint(*fp); cam.SetPosition(*(fp+d*600)); cam.SetViewUp(*up); cam.OrthogonalizeViewUp(); cam.SetViewAngle(20)
    lights(cam)
    # compute projected extent of mandible points to frame
    pts=ns.vtk_to_numpy(mand.GetPoints().GetData())
    vd=-d; u=np.array(cam.GetViewUp()); r=np.cross(vd,u)
    rel=pts-fp; X=rel@r; Y=rel@u
    cx=(X.max()+X.min())/2; cy=(Y.max()+Y.min())/2; fp2=fp+r*cx+u*cy
    ext=max(X.max()-X.min(),Y.max()-Y.min())
    dist=(ext/fill)/2/np.tan(np.radians(10))
    cam.SetFocalPoint(*fp2); cam.SetPosition(*(fp2+d*dist)); cam.SetViewUp(*u)
    ren.ResetCameraClippingRange()
    rw.Render()
    w=vtk.vtkWindowToImageFilter(); w.SetInput(rw); w.SetInputBufferTypeToRGB(); w.ReadFrontBufferOff(); w.Update()
    pw=vtk.vtkPNGWriter(); pw.SetFileName(f"{OUT}/{name}"); pw.SetInputConnection(w.GetOutputPort()); pw.Write(); print("wrote",name)
# front: camera anterior (-y) and above (+z)
fade_teeth(teeth,0.55); teeth.Modified()
shoot("3d_front.png", [0,-1,0.4], [0,0,1])
# oblique: from patient's left (+x), front (-y), above (+z)
fade_teeth(teeth,0.85); teeth.Modified()
shoot("3d_oblique.png", [1.0,-0.75,0.55], [0,0,1])
