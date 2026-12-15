from lcls_beamline_toolbox.xraywavetrace import optics
import pcdsdevices
import importlib

class DeviceLoader:

    def __init__(self, happi_client):
        allowed_types = ['ref.ReflaserL2SI', 'valve.VGC', 'valve.GateValve', 'valve.VFS', 'rtds_ebd.RTDSL0', 'pim.XPIM',
                         'pim.PPM', 'pim.IM3L0', 'pim.PIMWithFocus', 'pim.PIMWithLED', 'pim.PIMWithBoth', 'slits.Slits',
                         'slits.PowerSlits', 'slits.BeckhoffSlits', 'mirror.XOffsetMirror2D4PState',
                         'mirror.XOffsetMirrorNoBend','mirror.XOffsetMirrorStateCool','stopper.Stopper',
                         'valve.PPSStopper', 'ipm.IPM', 'attenuator.FEESolidAttenuator', 'attenuator.Attenuator',
                         'mirror.XOffsetMirrorXYState']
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
            if any(sub in item.device_class for sub in ['Reflaser','VGC','GateValve','Stopper']):
                sim_device = [optics.GateValve(item_name, z=item.z)]
            elif 'RTDSL0' in item.device_class:
                for mpa in device.lightpath_cpts:
                    sim_device.append(optics.GateValve(item_name+'_'+mpa, z=item.z))

            elif any(sub in item.device_class for sub in ['XPIM', 'PPM', 'PIM', 'IM3L0', 'IPM']):
                sim_device = [optics.PPM(item_name, z=item.z, FOV=5e-3, N=256)]

            elif 'Slits' in item.device_class:
                sim_device = [optics.Slit(item_name, z=item.z, x_width=5e-3, y_width=5e-3)]

            elif any(sub in item.device_class for sub in ['XOffsetMirror']):
                if line in item.output_branches:
                    sim_device = [optics.FlatMirror(item_name, z=item.z, alpha=item['nominal_pitch'],
                                                    length=item['length'], width=item['width'],
                                                    orientation=item['orientation'])]
                else:
                    orientation = item['orientation']
                    if orientation==0:
                        sim_device = [optics.Slit(item_name, z=item.z, x_width=5e-3, y_width=5e-3, dx=-2.5e-3)]
                    elif orientation==1:
                        sim_device = [optics.Slit(item_name, z=item.z, x_width=5e-3, y_width=5e-3, dy=2.5e-3)]
                    elif orientation==2:
                        sim_device = [optics.Slit(item_name, z=item.z, x_width=5e-3, y_width=5e-3, dx=2.5e-3)]
                    else:
                        sim_device = [optics.Slit(item_name, z=item.z, x_width=5e-3, y_width=5e-3, dy=-2.5e-3)]

            elif 'Attenuator' in item.device_class:
                sim_device = [optics.Attenuator(item_name, z=item.z)]

        elif item.z > 0:
            print(f'did not define {item_name}: {item.device_class}')





        return sim_device
