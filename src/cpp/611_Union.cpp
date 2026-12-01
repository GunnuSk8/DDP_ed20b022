#include <igl/readOFF.h>
#include <igl/copyleft/cgal/mesh_boolean.h>
#include <Eigen/Core>
#include <igl/writeOFF.h>
#include <iostream>
#include <string>
#include <chrono>

Eigen::MatrixXd VA, VB, VC;
Eigen::MatrixXi FA, FB, FC;

int main(int argc, char *argv[])
{
    // Check if mesh file argument is provided
    if (argc < 3)
    {

        std::cerr << "Usage: " << argv[0] << " <mesh_file1.off> " << "<mesh_file2.off>" << std::endl;
        return -1;
    }

    std::string mesh_file1 = argv[1];
    std::string mesh_file2 = argv[2];

    Eigen::MatrixXd V;
    Eigen::MatrixXi F;

    // Read the mesh
    if (!igl::readOFF(mesh_file1, VA, FA))
    {
        std::cerr << "Error: Could not read mesh file " << mesh_file1 << std::endl;
        return -1;
    }
    if (!igl::readOFF(mesh_file2, VB, FB))
    {
        std::cerr << "Error: Could not read mesh file " << mesh_file2 << std::endl;
        return -1;
    }
    // std::cout << "Read mesh with " << VA.rows() << " vertices and " << FA.rows() << " faces." << std::endl;
    // std::cout << "Read mesh with " << VB.rows() << " vertices and " << FB.rows() << " faces." << std::endl;
    auto start = std::chrono::high_resolution_clock::now();
    // Perform union operation
    igl::MeshBooleanType boolean_type = igl::MESH_BOOLEAN_TYPE_UNION;
    igl::copyleft::cgal::mesh_boolean(VA, FA, VB, FB, boolean_type, VC, FC);
    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> diff = end - start;
    std::cout << "Computed Union in " << diff.count() << " s." << std::endl;

    // write the output mesh
    if (!igl::writeOFF("union_output.off", VC, FC))
    {
        std::cerr << "Error: Could not write output mesh to union_output.off" << std::endl;
        return -1;
    }
    // std::cout << "Wrote union mesh with " << VC.rows() << " vertices and " << FC.rows() << " faces to union_output.off." << std::endl;

    return 0;
}