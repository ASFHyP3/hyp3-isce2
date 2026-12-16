from lxml import etree
from pytest import raises

from hyp3_isce2 import dem


def test_shift_isce_xml_to_pixel_center(tmp_path):
    dem_path = tmp_path / 'test.dem'
    xml_path = tmp_path / 'test.dem.xml'
    xml_path.write_text(
        '<imageFile>'
        '<component name="Coordinate1">'
        '<property name="startingValue"><value>16.0</value></property>'
        '<property name="delta"><value>0.0004</value></property>'
        '</component>'
        '<component name="Coordinate2">'
        '<property name="startingValue"><value>52.8</value></property>'
        '<property name="delta"><value>-0.0004</value></property>'
        '</component>'
        '</imageFile>'
    )

    shifted_xml = dem.shift_isce_xml_to_pixel_center(dem_path)
    root = etree.parse(shifted_xml).getroot()
    c1 = float(root.find("./component[@name='Coordinate1']/property[@name='startingValue']/value").text)
    c2 = float(root.find("./component[@name='Coordinate2']/property[@name='startingValue']/value").text)
    assert abs(c1 - 16.0002) < 1e-12
    assert abs(c2 - 52.7998) < 1e-12


def test_tag_dem_xml_as_ellipsoidal(tmp_path):
    dem_path = tmp_path / 'test_dem.tif'
    xml_path = str(dem_path) + '.xml'
    with open(xml_path, 'w') as f:
        f.write('<root><property name="test"><value>test_value</value></property></root>')

    tagged_xml_path = dem.tag_dem_xml_as_ellipsoidal(dem_path)

    root = etree.parse(tagged_xml_path).getroot()
    reference_value = root.find("./property[@name='reference']/value")
    assert reference_value is not None
    assert reference_value.text == 'WGS84'
    reference_doc = root.find("./property[@name='reference']/doc")
    assert reference_doc is not None
    assert reference_doc.text == 'Geodetic datum'


def test_distance_meters_to_degrees():
    assert dem.distance_meters_to_degrees(distance_meters=20, latitude=0) == (
        0.000179864321184,
        0.000179864321184,
    )
    assert dem.distance_meters_to_degrees(distance_meters=20, latitude=45) == (
        0.000254366562405,
        0.000179864321184,
    )
    assert dem.distance_meters_to_degrees(distance_meters=20, latitude=89.9) == (
        0.103054717208573,
        0.000179864321184,
    )
    assert dem.distance_meters_to_degrees(distance_meters=20, latitude=-45) == (
        0.000254366562405,
        0.000179864321184,
    )
    assert dem.distance_meters_to_degrees(distance_meters=20, latitude=-89.9) == (
        0.103054717208573,
        0.000179864321184,
    )
    # This is since cos(90) = 0, leading to a divide by zero issue.
    with raises(ZeroDivisionError):
        dem.distance_meters_to_degrees(20, 90)
    with raises(ZeroDivisionError):
        dem.distance_meters_to_degrees(20, -90)
