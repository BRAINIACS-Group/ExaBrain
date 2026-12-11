#include "adavn.h"

#include <deal.II/base/exceptions.h>
#include <deal.II/base/numbers.h>
#include <deal.II/lac/vector.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>

namespace ADAVN
{
  using namespace dealii;

  void Parameters::declare_parameters(ParameterHandler &prm)
  {
    prm.enter_subsection("ADAVN");
    prm.declare_entry("Enabled", "false", Patterns::Bool());
    prm.declare_entry("Setup only", "false", Patterns::Bool());
    prm.declare_entry("Forcing file", "forcing.csv", Patterns::FileName());
    prm.declare_entry("Mesh file", "annulus.inp", Patterns::FileName());
    prm.declare_entry("Stop file", "", Patterns::FileName(),
                      "Optional sentinel checked at completed beats, relative to the output directory.");
    prm.declare_entry("Case", "normal_pressure", Patterns::Selection("normal_pressure|severe_hypertension"));
    prm.declare_entry("Vessel ID", "0", Patterns::Integer(0));
    prm.declare_entry("Arclength start m", "0", Patterns::Double(0));
    prm.declare_entry("Arclength end m", "0", Patterns::Double(0));
    prm.declare_entry("Wall thickness mm", "1", Patterns::Double(0));
    prm.declare_entry("Radial cells", "4", Patterns::Integer(1));
    prm.declare_entry("Circumferential cells", "16", Patterns::Integer(3));
    prm.declare_entry("Axial cells", "8", Patterns::Integer(1));
    prm.leave_subsection();
  }

  void Parameters::parse_parameters(ParameterHandler &prm)
  {
    prm.enter_subsection("ADAVN");
    enabled = prm.get_bool("Enabled");
    setup_only = prm.get_bool("Setup only");
    forcing_file = prm.get("Forcing file");
    mesh_file = prm.get("Mesh file");
    stop_file = prm.get("Stop file");
    case_name = prm.get("Case");
    vessel_id = prm.get_integer("Vessel ID");
    start_m = prm.get_double("Arclength start m");
    end_m = prm.get_double("Arclength end m");
    wall_thickness_mm = prm.get_double("Wall thickness mm");
    radial_cells = prm.get_integer("Radial cells");
    circumferential_cells = prm.get_integer("Circumferential cells");
    axial_cells = prm.get_integer("Axial cells");
    prm.leave_subsection();

    if (enabled)
      AssertThrow(!forcing_file.empty() && !mesh_file.empty() &&
                    std::isfinite(start_m) && std::isfinite(end_m) &&
                    end_m > start_m && std::isfinite(wall_thickness_mm) &&
                    wall_thickness_mm > 0.0,
                  ExcMessage("ADAVN requires a positive axial interval and wall thickness."));
  }

  void Parameters::check_prepared_selection(const std::string &forcing_path) const
  {
    std::ifstream input(forcing_path + ".selection");
    std::string prepared_case, prepared_mesh, extra;
    unsigned int vessel, radial, circumferential, axial;
    double start, end, thickness;
    AssertThrow((input >> prepared_case >> vessel >> start >> end >> thickness >>
                   radial >> circumferential >> axial >> prepared_mesh) &&
                  !(input >> extra) && prepared_case == case_name &&
                  prepared_mesh == mesh_file && vessel == vessel_id &&
                  start == start_m && end == end_m &&
                  thickness == wall_thickness_mm && radial == radial_cells &&
                  circumferential == circumferential_cells && axial == axial_cells,
                ExcMessage("ADAVN prepared selection is missing or differs from the "
                           "parameters. Regenerate the forcing and mesh."));
  }

  WallMotion::WallMotion(const std::string &path)
    : Function<3>(4)
  {
    std::ifstream input(path);
    AssertThrow(input.is_open(), ExcMessage("Cannot open ADAVN forcing " + path));
    std::string line;
    AssertThrow(static_cast<bool>(std::getline(input, line)),
                ExcMessage("Empty ADAVN forcing " + path));
    if (!line.empty() && line.back() == '\r')
      line.pop_back();
    AssertThrow(line == "time_s,axial_position_m,area_m2",
                ExcMessage("Invalid ADAVN CSV header in " + path));

    unsigned int row = 1;
    while (std::getline(input, line))
      {
        ++row;
        std::istringstream fields(line);
        double time, axial, cross_section;
        char comma1, comma2, extra;
        const auto invalid_row = ExcMessage("Invalid ADAVN CSV data at row " +
                                            std::to_string(row));
        AssertThrow((fields >> time >> comma1 >> axial >> comma2 >> cross_section) &&
                      !(fields >> extra) && comma1 == ',' && comma2 == ',' &&
                      std::isfinite(time) && time >= 0.0 &&
                      std::isfinite(axial) && axial >= 0.0 &&
                      std::isfinite(cross_section) && cross_section > 0.0,
                    invalid_row);
        if (times.empty() || time != times.back())
          {
            AssertThrow(times.empty() || (time > times.back() &&
                          area.back().size() == positions.size()),
                        invalid_row);
            times.push_back(time);
            area.emplace_back();
          }
        axial *= 1000.0;
        const auto station = area.back().size();
        if (times.size() == 1)
          {
            AssertThrow(std::isfinite(axial) &&
                          (positions.empty() || axial > positions.back()),
                        invalid_row);
            positions.push_back(axial);
          }
        else
          AssertThrow(station < positions.size() && axial == positions[station],
                      invalid_row);
        area.back().push_back(cross_section);
      }

    AssertThrow(input.eof() && times.size() >= 2 && positions.size() >= 2 &&
                  times.front() == 0.0 && positions.front() == 0.0 &&
                  area.back() == area.front(),
                ExcMessage("ADAVN forcing must start at zero phase and arclength "
                           "and end with an identical periodic seam row at each station."));

    const auto radius_mm = [](const double area_m2)
    {
      return 1000.0 * std::sqrt(area_m2 / numbers::PI);
    };
    mean_radius_mm.resize(positions.size());
    for (unsigned int z = 0; z < positions.size(); ++z)
      {
        double integral = 0.0;
        const double initial_radius = radius_mm(area[0][z]);
        double r0 = initial_radius;
        for (unsigned int i = 1; i < times.size(); ++i)
          {
            const double r1 = radius_mm(area[i][z]);
            // Integral mean of sqrt of a linear area segment.
            const double mean_offset = (r0 - initial_radius) +
              (r1 - r0) * (r0 + 2.0*r1) / (3.0 * (r0 + r1));
            integral += (times[i] - times[i-1]) * mean_offset;
            r0 = r1;
          }
        mean_radius_mm[z] = initial_radius + integral / period();
      }
  }

  double WallMotion::period() const
  {
    return times.back();
  }

  double WallMotion::length_mm() const
  {
    return positions.back();
  }

  double WallMotion::station_displacement_mm(const unsigned int z,
                                              const double phase) const
  {
    const auto i = std::upper_bound(times.begin(), times.end(), phase) - times.begin() - 1;
    const double fraction = (phase - times[i]) / (times[i+1] - times[i]);
    const double interpolated_area = area[i][z] +
                                      fraction * (area[i+1][z] - area[i][z]);
    return 1000.0 * std::sqrt(interpolated_area / numbers::PI) - mean_radius_mm[z];
  }

  double WallMotion::displacement_mm(double z, const double time) const
  {
    const double tolerance = 1.0e-10 * std::max(1.0, length_mm());
    AssertThrow(std::isfinite(z) && z >= -tolerance && z <= length_mm() + tolerance &&
                  std::isfinite(time) && time >= 0.0,
                ExcMessage("ADAVN wall motion query lies outside the forcing domain."));
    z = std::clamp(z, 0.0, length_mm());
    const double phase = std::fmod(time, period());
    const auto z1 = std::min<std::size_t>(std::upper_bound(positions.begin(),
                       positions.end(), z) - positions.begin(), positions.size() - 1);
    const auto z0 = z1 - 1;
    const double fraction = (z - positions[z0]) / (positions[z1] - positions[z0]);
    const double displacement = (1.0 - fraction) * station_displacement_mm(z0, phase) +
                                 fraction * station_displacement_mm(z1, phase);
    // Smoothly start from the undeformed reference mesh over the first beat.
    const double s = std::min(1.0, time / period());
    return s*s*(3.0 - 2.0*s) * displacement;
  }

  void WallMotion::set_step(const double previous, const double current)
  {
    previous_time = previous;
    set_time(current);
  }

  void WallMotion::vector_value(const Point<3> &point, Vector<double> &values) const
  {
    const double radius = std::hypot(point[0], point[1]);
    AssertThrow(radius > 0.0, ExcMessage("The ADAVN lumen wall cannot touch its axis."));
    const double increment = displacement_mm(point[2], get_time()) -
                             displacement_mm(point[2], previous_time);
    values = 0.0;
    values[0] = increment * point[0] / radius;
    values[1] = increment * point[1] / radius;
  }
}
