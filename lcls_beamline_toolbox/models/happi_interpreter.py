from lcls_beamline_toolbox.xraywavetrace import optics
import pcdsdevices
import importlib
import numpy as np

class DeviceLoader:

    def __init__(self, happi_client):
        allowed_types = ['ref.ReflaserL2SI', 'valve.VGC', 'valve.GateValve', 'valve.VFS', 'rtds_ebd.RTDSL0', 'pim.XPIM',
                         'pim.PPM', 'pim.IM3L0', 'pim.PIMWithFocus', 'pim.PIMWithLED', 'pim.PIMWithBoth', 'slits.Slits',
                         'slits.PowerSlits', 'slits.BeckhoffSlits', 'mirror.XOffsetMirror2D4PState',
                         'mirror.XOffsetMirrorNoBend','mirror.XOffsetMirrorStateCool','stopper.Stopper',
                         'valve.PPSStopper', 'ipm.IPM', 'attenuator.FEESolidAttenuator', 'attenuator.Attenuator',
                         'mirror.XOffsetMirrorXYState', 'inout.LightpathInOutRecordPositioner',
                         'pulsepicker.PulsePicker', 'gbs.GratingBeamSplitterTarget', 'he_lodcm.HE_LODCM',
                         'spectrometer.DCCMono', 'wfs.WaveFrontSensorTarget']
        self.allowed_types = []
        for device_type in allowed_types:
            self.allowed_types.append('pcdsdevices.'+device_type)
        self.client = happi_client

    def define_sim_device(self, item_name, line='L0'):

        # import device class
        item = self.client.find_item(name=item_name)

        sim_device = []
        # figure out how to instantiate simulation device

        if str(item.device_class) in self.allowed_types and item.lightpath:
            device = self.client.load_device(name=item_name)
            # if 'Reflaser' in item.device_class or 'VGC' in item.device_class:
            if any(sub in item.device_class for sub in ['Reflaser','VGC','GateValve','Stopper','LightpathInOut']):
                sim_device = [optics.GateValve(item_name, z=item.z)]
            elif 'RTDSL0' in item.device_class:
                for mpa in device.lightpath_cpts:
                    sim_device.append(optics.GateValve(item_name+'_'+mpa, z=item.z))

            elif any(sub in item.device_class for sub in ['XPIM', 'PPM', 'PIM', 'IM3L0', 'IPM']):
                sim_device = [optics.PPM(item_name, z=item.z, FOV=5e-3, N=256)]

            # elif 'Slits' in item.device_class:
            elif any(sub in item.device_class for sub in ['Slits', 'PulsePicker']):
                sim_device = [optics.Slit(item_name, z=item.z, x_width=5e-3, y_width=5e-3)]

            elif 'GratingBeamSplitter' in item.device_class:
                if line in item.output_branches:
                    sim_device = [optics.TransmissionGrating(item_name, z=item.z, pitch=700e-9, phase_shift=np.pi/4,
                                                             E0=9000, order=-1)]
                else:
                    sim_device = [optics.TransmissionGrating(item_name, z=item.z, pitch=700e-9, phase_shift=np.pi / 4,
                                                             E0=9000, order=0)]

            elif any(sub in item.device_class for sub in ['XOffsetMirror']):
                if line in item.output_branches:
                    sim_device = [optics.FlatMirror(item_name, z=item.z, alpha=item['nominal_pitch'],
                                                    length=item['length'], width=item['width'],
                                                    orientation=item['orientation'])]
                else:
                    orientation = item['orientation']
                    if orientation==0:
                        sim_device = [optics.Slit(item_name, z=item.z, x_width=50e-3, y_width=5e-3, dx=25e-3)]
                    elif orientation==1:
                        sim_device = [optics.Slit(item_name, z=item.z, x_width=5e-3, y_width=20e-3, dy=10e-3)]
                    elif orientation==2:
                        sim_device = [optics.Slit(item_name, z=item.z, x_width=50e-3, y_width=5e-3, dx=-25e-3)]
                    else:
                        sim_device = [optics.Slit(item_name, z=item.z, x_width=5e-3, y_width=20e-3, dy=-10e-3)]

            elif 'Attenuator' in item.device_class:
                sim_device = [optics.Attenuator(item_name, z=item.z)]

            elif 'LODCM' in item.device_class:
                if line in item.output_branches:
                    sim_device = [optics.Crystal(item_name+'_xl1', hkl=[1,1,1], material='Si', E0=9000, z=item.z)]
                else:
                    sim_device = [optics.Slit(item_name, z=item.z, x_width=20e-3, y_width=20e-3, dx=10e-3)]

            elif 'DCCM' in item.device_class:
                xl11 = optics.Crystal(item_name+'_xl11', hkl=[1,1,1], material='Si', E0=10275, z=item.z)
                delta_z = np.cos(xl11.alpha)*52e-3
                xl12 = optics.Crystal(item_name+'_xl12', hkl=[1,1,1], material='Si', E0=10275,
                                      z=item.z+delta_z, orientation=2)
                z_spacing = 332.64e-3 + 2*25.5e-3*np.cos(xl11.alpha)
                xl22 = optics.Crystal(item_name+'_xl22', hkl=[1,1,1], material='Si', E0=10275, z=item.z+z_spacing)
                xl21 = optics.Crystal(item_name + '_xl21', hkl=[1, 1, 1], material='Si', E0=10275, z=xl22.z - delta_z,
                                      orientation=2)

                sim_device = [xl11, xl12, xl21, xl22]

            elif 'WaveFrontSensor' in item.device_class:
                # replace this with actual wavefront sensor later
                # sim_device = [optics.WFS(item_name, z=item.z)]
                sim_device = [optics.GateValve(item_name, z=item.z)]

        elif item.z > 0:
            print(f'did not define {item_name}: {item.device_class}')





        return sim_device
